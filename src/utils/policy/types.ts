/**
 * The shapes the policy layer passes around. Kept apart from the logic so the
 * CLI bundle, the tests and the Python adapter's JSON all read one definition.
 *
 * A checker (layout, serve-check, data fit, memory plan) reports a finding in
 * its own words with its own severity. The policy file decides what that
 * severity means HERE: off, info, warn or block, waived until a date by a named
 * owner, or already known in the baseline. None of that changes what the checker
 * computed; it only changes whether the run is allowed to proceed.
 */

export type Severity = 'block' | 'warn' | 'info';
export type RuleLevel = Severity | 'off';

/** The checkers a rule id may be namespaced under: `<checker>/<rule>`. */
export const CHECKERS = ['layout', 'serve', 'data-fit', 'memory', 'lint', 'change', 'budget', 'policy', 'admission', 'pin'] as const;
export type Checker = (typeof CHECKERS)[number];

/** One finding from a checker, before the policy is applied. */
export interface Finding {
  /** Namespaced rule id, e.g. `layout/tp-heads`. */
  rule: string;
  /** The checker's own severity. */
  severity: Severity;
  title: string;
  detail?: string;
  fix?: string;
  checker: Checker;
  /** The model the check ran on (HF id or graph path). */
  model?: string;
  /** The file this run was checked from (`--source`), repo-relative. */
  path?: string;
  /** For a finding about the policy file itself: the 1-based line it points at. */
  line?: number;
  /** Opaque passthrough for callers (the Python adapter uses it to map back). */
  ref?: unknown;
}

export interface WaiverScope {
  /** Glob over the model id, e.g. `Qwen/*`. */
  model?: string;
  /** Glob over the repo-relative source path, e.g. `deploy/**`. */
  path?: string;
  /** Glob over the cluster name (`--cluster`, `NEURARCH_CLUSTER`, the SLURM cluster). */
  cluster?: string;
}

/** A waiver as written, in the policy file, a preset, or an inline comment. */
export interface WaiverInput extends WaiverScope {
  rule: string;
  reason?: string;
  owner?: string;
  created?: string;
  expires?: string;
  /** Where it was written, so dates can come from git blame and findings can point at it. */
  origin: { kind: 'policy' | 'preset' | 'inline'; file?: string; line?: number; preset?: string };
}

/** A waiver after its dates are settled. */
export interface ResolvedWaiver extends WaiverInput {
  created: string;
  createdSource: 'written' | 'git-blame' | 'first-seen' | 'today';
  expires: string;
  expiresSource: 'written' | 'defaulted';
  /** Why the waiver cannot apply at all (no owner, no reason, unknown rule shape). */
  invalid?: string;
  expired: boolean;
  /** Stable key for the first-seen store and for "this waiver was used". */
  key: string;
}

export interface PolicyDefaults {
  gpu?: string;
  /** The fleet: cards a fit is judged against. */
  cards?: string[];
  headroom?: number;
  seq_len?: number;
  /** Run ModelAudit over the weights on this machine in `scan` and `gate`, as if --modelaudit were given. */
  modelaudit?: boolean;
}

export interface PolicyBudget {
  max_params?: number;
  max_cost_per_run_usd?: number;
  /** Cards a job may request. */
  cards_allowed?: string[];
}

/** The effective policy, after presets are merged and renames applied. */
export interface Policy {
  version: 1;
  defaults: PolicyDefaults;
  rules: Record<string, RuleLevel>;
  budget: PolicyBudget;
  /** Serving engines a launch may use; empty means any. */
  engines: string[];
  waivers: WaiverInput[];
  renamed_rules: Record<string, string>;
  /** Presets that were merged, in order, for the record. */
  presets: string[];
  /** The file this was read from, repo-relative when known. */
  file?: string;
}

/** What the policy decided about one finding. */
export interface Judged extends Finding {
  /** The level after the `rules:` overrides. */
  effective: RuleLevel;
  waiver?: { owner: string; reason: string; expires: string; kind: 'policy' | 'preset' | 'inline'; file?: string; line?: number };
  baseline?: 'new' | 'existing';
  /** `neurarchFinding/v1`: stable over runs, see baseline.ts. */
  fingerprint: string;
  /** True when this finding counts toward the exit code. */
  gates: boolean;
}

/** Facts a budget line is checked against. Any field may be missing. */
export interface BudgetFacts {
  model?: string;
  params?: number;
  estCostUsd?: number;
  /** Cards the run asks for (`--gpu`, an sbatch gres, a SkyPilot accelerator). */
  cards?: string[];
  engine?: string;
  ref?: unknown;
}

export interface EvalContext {
  model?: string;
  path?: string;
  cluster?: string;
}
