/**
 * Thin adapters from each checker's own report to the policy layer's
 * `Finding`. Nothing here re-decides what a checker decided: the rule id gets a
 * namespace and the words are carried through unchanged. The checkers
 * themselves (parallelLayout.ts, serveConfigCheck.ts, configDataFit.ts, the
 * memory plan) are not imported, only their output shapes are read, so a
 * change inside a checker never needs a change here.
 *
 * The memory adapter is the one place that computes: the memory plan reports
 * a peak and leaves the card to the reader, so "does the named card hold it at
 * this policy's headroom" is answered here, from the plan's own numbers.
 */
import type { BudgetFacts, Checker, Finding, Policy, Severity } from './types';

interface Ctx { model?: string; path?: string }

interface CheckerFinding { rule: string; severity: string; title: string; detail?: string; fix?: string }

function norm(sev: string): Severity {
  return sev === 'block' || sev === 'error' ? 'block' : sev === 'warn' || sev === 'warning' ? 'warn' : 'info';
}

function carry(checker: Checker, fs: CheckerFinding[] | undefined, ctx: Ctx): Finding[] {
  return (fs ?? []).map((f) => ({
    checker, rule: `${checker}/${f.rule}`, severity: norm(f.severity), title: f.title,
    ...(f.detail ? { detail: f.detail } : {}), ...(f.fix ? { fix: f.fix } : {}),
    model: ctx.model, path: ctx.path,
  }));
}

/** `neurarch layout`: parallelLayout.ts findings. */
export const fromLayout = (report: { findings?: CheckerFinding[] }, ctx: Ctx) => carry('layout', report.findings, ctx);

/** `neurarch serve-check`: serveConfigCheck.ts findings. */
export const fromServe = (report: { findings?: CheckerFinding[] }, ctx: Ctx) => carry('serve', report.findings, ctx);

/** `--seq-len / --tokenizer-size / ...`: configDataFit.ts findings. */
export const fromDataFit = (report: { findings?: CheckerFinding[] }, ctx: Ctx) => carry('data-fit', report.findings, ctx);

/** The graph lint the parameter check runs (`{rule, message, severity}`). */
export function fromLint(fs: Array<{ rule: string; message: string; severity: string }> | undefined, ctx: Ctx): Finding[] {
  return (fs ?? []).filter((f) => f.severity === 'block' || f.severity === 'warn' || f.severity === 'info')
    .map((f) => ({ checker: 'lint' as const, rule: `lint/${f.rule}`, severity: norm(f.severity), title: f.message, model: ctx.model, path: ctx.path }));
}

/** The change record's gate (`--lora / --quant / --fit / --serve`). */
export function fromChangeGate(gate: { blockers?: Array<{ title: string; detail?: string; rule?: string }>; warnings?: Array<{ title: string; detail?: string; rule?: string }> } | undefined, ctx: Ctx): Finding[] {
  if (!gate) return [];
  const slug = (f: { title: string; rule?: string }) => f.rule ?? (f.title.includes('allow_gpu') ? 'gpu-not-allowed' : f.title.includes('does not run') ? 'base-does-not-run' : 'gate');
  const one = (f: { title: string; detail?: string; rule?: string }, severity: Severity): Finding => ({
    checker: 'change', rule: `change/${slug(f)}`, severity, title: f.title.replace(/^change:\s*/, ''), ...(f.detail ? { detail: f.detail } : {}), model: ctx.model, path: ctx.path,
  });
  return [...(gate.blockers ?? []).map((f) => one(f, 'block')), ...(gate.warnings ?? []).map((f) => one(f, 'warn'))];
}

export interface CardSpec { name: string; gb: number; id?: string }

/**
 * Card names compared as tokens: `a100` allows `A100 (80GB)`, `a100-80g`
 * allows `A100-80GB`, and `a10` does not allow `A100` (a plain prefix test
 * would). A trailing memory token may be abbreviated (`80g` for `80gb`).
 */
export function cardMatches(allowed: string, card: string): boolean {
  const toks = (s: string) => s.toLowerCase().replace(/:\d+$/, '').split(/[^a-z0-9]+/).filter(Boolean);
  const a = toks(allowed);
  const c = toks(card);
  if (!a.length || a.length > c.length) return false;
  return a.every((t, i) => t === c[i] || (/^\d/.test(t) && c[i].startsWith(t)));
}

export function resolveCard(name: string | undefined, cards: CardSpec[]): CardSpec | undefined {
  if (!name) return undefined;
  const hits = cards.filter((c) => cardMatches(name, c.name) || (c.id != null && cardMatches(name, c.id)));
  return hits.length === 1 ? hits[0] : undefined;
}

/**
 * Training or inference peak against cards. `peakGb` is the plan's estimate,
 * `upperGb` its calibrated upper bound when it has one. A named card that does
 * not hold the estimate is a block (the job will run out of memory); one that
 * holds the estimate and not the upper bound is a warning (measure once).
 * With a fleet (`defaults.cards`) and no named card, a fleet with no card
 * that holds it is a block.
 */
export function memoryFindings(
  plan: { peakGb?: number | null; upperGb?: number | null; kind: 'training' | 'inference' },
  opts: { gpu?: string; fleet?: string[]; headroom?: number; cards: CardSpec[] },
  ctx: Ctx,
): Finding[] {
  const peak = plan.peakGb;
  if (peak == null || !Number.isFinite(peak) || peak <= 0) return [];
  const h = opts.headroom ?? 1.15;
  const need = peak * h;
  const upper = plan.upperGb != null && plan.upperGb > 0 ? plan.upperGb * h : null;
  const gb = (x: number) => `${x.toFixed(1)} GB`;
  const out: Finding[] = [];
  const base = { checker: 'memory' as const, model: ctx.model, path: ctx.path };
  const card = resolveCard(opts.gpu, opts.cards);
  if (card) {
    if (need > card.gb) {
      out.push({ ...base, rule: `memory/${plan.kind}-peak-over-card`, severity: 'block',
        title: `${plan.kind === 'training' ? 'Training' : 'Inference'} peak ${gb(need)} (${gb(peak)} x ${h} headroom) does not fit ${card.name}`,
        detail: `The ${plan.kind} peak is derived from the config, not measured.`,
        fix: plan.kind === 'training' ? 'Lower the batch, enable activation checkpointing, shard (FSDP / ZeRO-3), or use a larger card.' : 'Lower the batch or context, quantize the weights, or use a larger card.' });
    } else if (upper != null && upper > card.gb) {
      out.push({ ...base, rule: `memory/${plan.kind}-peak-borderline`, severity: 'warn',
        title: `${plan.kind === 'training' ? 'Training' : 'Inference'} peak fits ${card.name} at the estimate (${gb(need)}) but not at the upper bound (${gb(upper)})`,
        detail: 'The upper bound is the estimate times the held-out calibration multiplier.',
        fix: 'Measure one step at this batch before reserving.' });
    }
  } else if (opts.fleet?.length) {
    const fleet = opts.fleet.map((f) => resolveCard(f, opts.cards)).filter((c): c is CardSpec => !!c);
    if (fleet.length && !fleet.some((c) => need <= c.gb)) {
      out.push({ ...base, rule: `memory/${plan.kind}-peak-over-fleet`, severity: 'block',
        title: `No card in the fleet holds the ${plan.kind} peak of ${gb(need)} (${fleet.map((c) => c.name).join(', ')})`,
        detail: 'The fleet is `defaults.cards` in the policy file.',
        fix: 'Shard the job across cards, lower the batch, or change the fleet.' });
    }
  }
  return out;
}

/**
 * Budget lines from the policy against what a run states. A missing fact is
 * not a pass and not a failure: the line is simply not checked, and the
 * caller's own output says what was not given.
 */
export function budgetFindings(policy: Policy | undefined, facts: BudgetFacts[], ctx: Ctx & { path?: string }): Finding[] {
  if (!policy) return [];
  const out: Finding[] = [];
  const b = policy.budget;
  const human = (n: number) => (n >= 1e9 ? `${(n / 1e9).toFixed(2)}B` : n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : String(Math.round(n)));
  for (const f of facts) {
    const base = { checker: 'budget' as const, model: f.model ?? ctx.model, path: ctx.path, ref: f.ref };
    if (b.max_params != null && f.params != null && f.params > b.max_params) {
      out.push({ ...base, rule: 'budget/max-params', severity: 'block', title: `${human(f.params)} parameters, over the ${human(b.max_params)} line`, detail: 'budget.max_params in the policy file.', fix: 'Use a smaller model, or raise the line in the policy with a reason in the commit.' });
    }
    if (b.max_cost_per_run_usd != null && f.estCostUsd != null && f.estCostUsd > b.max_cost_per_run_usd) {
      out.push({ ...base, rule: 'budget/max-cost-per-run', severity: 'block', title: `One run is quoted at $${f.estCostUsd.toFixed(2)}, over the $${b.max_cost_per_run_usd.toFixed(2)} line`, detail: 'budget.max_cost_per_run_usd in the policy file; the quote is at list price.', fix: 'Train on less data, a cheaper card, or fewer epochs; or raise the line.' });
    }
    if (b.cards_allowed?.length) {
      for (const c of f.cards ?? []) {
        if (!b.cards_allowed.some((a) => cardMatches(a, c))) {
          out.push({ ...base, rule: 'budget/card-not-allowed', severity: 'block', title: `${c} is not an allowed card (${b.cards_allowed.join(', ')})`, detail: 'budget.cards_allowed in the policy file.', fix: `Request one of ${b.cards_allowed.join(', ')}.` });
        }
      }
    }
    if (policy.engines.length && f.engine && !policy.engines.includes(f.engine)) {
      out.push({ ...base, rule: 'budget/engine-not-allowed', severity: 'block', title: `${f.engine} is not an allowed serving engine (${policy.engines.join(', ')})`, detail: '`engines` in the policy file.', fix: `Serve with ${policy.engines.join(' or ')}.` });
    }
  }
  return out;
}
