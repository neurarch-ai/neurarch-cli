/**
 * lintGraph — the graph-only half of the lint engine, with NO dependency on the
 * PyTorch source parser (and therefore none on web-tree-sitter's wasm). This is
 * what a serverless verifier endpoint bundles: `esbuild src/utils/lintGraph.ts`
 * pulls in only the advisor + shape propagator, no wasm to load at cold start.
 *
 * lintEngine.ts re-exports everything here so its public API is unchanged; the
 * .py-source path (parsePyTorchCode / physics) stays there, importing this.
 */
import type { ModelArchitecture } from '@/types';
import { runAdvisorRules, ADVISOR_RULE_IDS } from './architectureAdvisor';
import { FLOW_DEPENDENT_SHAPE_KINDS, downstreamOfInferredEdges, propagateShapes, type ShapeIssueKind } from './shapeInference';

export type EngineSeverity = 'block' | 'warn' | 'info';

export interface EngineFinding {
  /** Stable rule id, e.g. 'high-dropout' or a shape kind like 'head-dim-divisibility'. */
  rule: string;
  severity: EngineSeverity;
  message: string;
  /** The offending layer, when the rule pins one. Undefined for whole-model rules. */
  componentName?: string;
  componentType?: string;
}

/** Advisor severities → CI severities. */
function advisorSeverity(sev: 'error' | 'warning' | 'info'): EngineSeverity {
  return sev === 'error' ? 'block' : sev === 'warning' ? 'warn' : 'info';
}

/**
 * Shape-issue severities. Structural impossibilities block; soft mismatches
 * warn. Two kinds are intentionally dropped for CI, both because CI lints raw
 * .py whose true input shape is unknown:
 *   - 'no-input-shape' would fire on almost every file as pure noise.
 *   - 'linear-in-mismatch' compares a Linear's inFeatures against the parser's
 *     DEFAULTED input shape, so it mismatches on essentially every Linear. It
 *     stays fully active in-app, where the Input node carries a real shape.
 *   - 'norm-width-mismatch' is the same comparison for a norm, and the .py
 *     parser defaults an unreadable normalized_shape to 768. Same treatment.
 */
const SHAPE_SEVERITY: Partial<Record<ShapeIssueKind, EngineSeverity>> = {
  'head-dim-divisibility': 'block',
  'gqa-head-divisibility': 'block',
  'merge-shape-mismatch': 'block',
  'compute-error': 'block',
  // A type the registry doesn't know halts propagation, making everything
  // downstream unverifiable, and the trainer codegen drops the layer. Grounded
  // run 2026-08-20: such a design trained to below-random accuracy with a
  // clean static verdict. Unverifiable must never read as fine.
  'unknown-layer-type': 'block',
  // A cycle has no forward order; PyTorch has no way to run it.
  'graph-cycle': 'block',
  'invalid-output-shape': 'warn',
  'attention-in-mismatch': 'warn',
};

/** Rule ids the shape propagator can emit (the subset CI surfaces). */
export const SHAPE_RULE_IDS: string[] = Object.keys(SHAPE_SEVERITY);

/**
 * Every rule id this engine can emit: the advisor rules plus the shape rules.
 *
 * Exported so a caller can state HOW MANY checks ran without guessing.
 * "30 checks passed" on a public badge has to be a number we can defend, and
 * the only defensible source is the rule registry itself.
 */
export const ALL_RULE_IDS: string[] = [
  ...new Set([...ADVISOR_RULE_IDS, ...SHAPE_RULE_IDS]),
];

function dedupe(findings: EngineFinding[]): EngineFinding[] {
  const seen = new Set<string>();
  const out: EngineFinding[] = [];
  for (const f of findings) {
    const key = `${f.rule}::${f.componentName ?? ''}`;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(f);
  }
  return out;
}

/** Run the full graph engine over an already-parsed model. */
export function lintModelGraph(model: ModelArchitecture): EngineFinding[] {
  /*
   * This is exported from a public MIT bundle (the neurarch-lint Action, the
   * lint CLI, the VS Code extension) as well as being called behind
   * /api/v1/lint, which does check the shape first. Outside that handler
   * nothing does, and a linter that throws on a malformed model is a linter
   * that takes the caller's build down with it — the one job it must not do.
   *
   * An unreadable model yields no findings rather than an exception. That is
   * safe here specifically because a finding list is not a verdict: nothing
   * downstream reads `[]` as "checked and clean" without also having asked for
   * the graph, which is why /api/v1/check gets the stricter treatment instead.
   */
  if (!model || !Array.isArray(model.components)) return [];
  /*
   * Guarding the container is not guarding the contents. My first version of
   * this checked `Array.isArray(components)` and still threw on `[null]`,
   * which is the same mistake as #106 (the actions inside a result were
   * bounded, the array holding the results was not). A null entry is not a
   * layer, so it is dropped rather than crashed on.
   */
  const usable = model.components.filter(
    (c): c is (typeof model.components)[number] => !!c && typeof c === 'object',
  );
  if (usable.length !== model.components.length) {
    model = { ...model, components: usable };
  }
  const byId = new Map(model.components.map(c => [c.id, c]));
  const findings: EngineFinding[] = [];

  for (const issue of runAdvisorRules(model)) {
    const target = issue.affectedIds.map(id => byId.get(id)).find(Boolean);
    findings.push({
      rule: issue.ruleId,
      severity: advisorSeverity(issue.severity),
      message: issue.suggestion ? `${issue.message} Fix: ${issue.suggestion}` : issue.message,
      componentName: target?.name,
      componentType: target?.type,
    });
  }

  const unreliableFlow = downstreamOfInferredEdges(model);
  for (const issue of propagateShapes(model).issues) {
    const severity = SHAPE_SEVERITY[issue.kind];
    if (!severity) continue;
    if (FLOW_DEPENDENT_SHAPE_KINDS.has(issue.kind)
      && issue.componentName && unreliableFlow.has(issue.componentName)) continue;
    findings.push({
      rule: issue.kind,
      severity,
      message: issue.message,
      componentName: issue.componentName,
      componentType: issue.componentType,
    });
  }

  return dedupe(findings);
}

/**
 * How much of this graph's topology the importer inferred rather than read.
 *
 * A caller that only sees findings cannot tell a clean file from a file whose
 * rules were held back, and those are very different answers. Every surface
 * that lints a .py (the CLI, the Action, the VS Code extension, the MCP) can
 * print this next to the count, so "no findings" never has to be read as a
 * verdict it did not earn.
 *
 * `inferred` is 0 for any graph that was drawn rather than parsed.
 */
export interface EdgeProvenance {
  total: number;
  inferred: number;
  /** Edges chained by statement order with no variable carrying the value. */
  constructionOrder: number;
  /** Edges that step over an add or concat the graph has no node for. */
  unmodelledMerge: number;
  /** Traced edges where a shape-changing op without a node sits between the two layers. */
  unmodelledOp: number;
}

export function edgeProvenance(model: ModelArchitecture): EdgeProvenance {
  const edges = model?.connections ?? [];
  const constructionOrder = edges.filter(c => c.inferred === 'construction-order').length;
  const unmodelledMerge = edges.filter(c => c.inferred === 'unmodelled-merge').length;
  const unmodelledOp = edges.filter(c => c.inferred === 'unmodelled-op').length;
  return {
    total: edges.length,
    inferred: constructionOrder + unmodelledMerge + unmodelledOp,
    constructionOrder,
    unmodelledMerge,
    unmodelledOp,
  };
}

/** A rolled-up verdict from a set of findings — what the API returns. */
export interface GraphVerdict {
  verdict: 'pass' | 'warn' | 'fail';
  counts: { block: number; warn: number; info: number };
  findings: EngineFinding[];
}

export function verdictFor(findings: EngineFinding[]): GraphVerdict {
  const counts = { block: 0, warn: 0, info: 0 };
  for (const f of findings) counts[f.severity]++;
  return {
    verdict: counts.block > 0 ? 'fail' : counts.warn > 0 ? 'warn' : 'pass',
    counts,
    findings,
  };
}
