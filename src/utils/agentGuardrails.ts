/**
 * agentGuardrails — pre-apply validation pipeline for agent actions.
 *
 * Formalises the impact-preview flow into a four-gate pipeline (mirrors
 * WorkflowX's "four guardrails before proposals reach the user"):
 *
 *   1. Classify — separate destructive / risky / safe actions
 *   2. Estimate — blast radius via modelImpact + new gates (param explosion,
 *                 cycle, orphan, scope creep)
 *   3. Decide   — does the user need to see a preview? (rule + setting)
 *   4. Apply    — caller does this; we don't touch the store here
 *
 * The previous version of this flow lived inline in AgentPanel.sendMessage.
 * Pulling it out makes it testable and lets new gates (cycle detection,
 * param-explosion warning) drop in without re-touching the panel.
 */
import type { AgentAction } from './agentClient';
import type { ModelArchitecture, MLComponent, ComponentType } from '@/types';
import { analyzeImpact, resolveTargets, resolveByPattern, type ImpactReport } from './modelImpact';
import { previewShapeIssues, type ShapeIssue } from './shapeInference';
import { validateParamValue } from './paramConstraints';
import { normalizeComponentType, uniqueNameIn } from './executorResolve';
import { componentRegistry } from '@/components/MLComponents/componentRegistry';
import { planDimScale, applyDimScalePlan } from './dimScaling';
import { createBlock } from './blockLibrary';

// ─── Classification ──────────────────────────────────────────────────────────

/**
 * Every gate `runGuardrails` can emit a finding from.
 *
 * Exported so a count can be DERIVED rather than written down. The hero already
 * derives its layer and block counts from their registries, which is why those
 * two numbers have never drifted; the check count was prose ("Anti-pattern
 * checks") precisely because there was nothing to derive it from. Copy that
 * quotes a number should read it from here, not restate it.
 *
 * `guardrailGateIdsInSync` in `counts.test.ts` asserts this list equals the
 * `gate:` values actually used below, so adding a gate without listing it here
 * fails the build rather than silently under-reporting.
 */
export const GUARDRAIL_GATE_IDS: readonly string[] = [
  'impact',
  'param-explosion',
  'cycle',
  'orphan',
  'shape',
  'param-range',
];

/** Actions that REQUIRE an impact preview before touching the canvas. */
export const DESTRUCTIVE_ACTIONS: ReadonlySet<string> = new Set([
  'delete_component',
  'delete_components_matching',
  'rename_components_matching',
  'clear_canvas',
  'replace_model',
]);

/** Actions that don't mutate component state. NOTE: "safe" means "no canvas
 *  mutation", not "no consequences"; see highConsequenceSideEffects below
 *  for the subset (start_training, use_dataset, ...) that still requires
 *  explicit user approval before dispatch. */
export const SAFE_ACTIONS: ReadonlySet<string> = new Set([
  'fit_to_screen', 'auto_layout', 'select_component', 'select_multiple',
  'undo', 'redo', 'save_snapshot',
  'open_hf_importer', 'open_cost_estimator', 'export_report', 'export_model_card',
  'copy_share_url', 'open_library', 'open_training_tracker',
  'open_architecture_analysis',
  'show_gradient_flow', 'show_onnx_tab', 'open_llm_analyzer',
  'open_marketplace', 'open_arch_fingerprint',
  'open_arch_advisor', 'open_arch_lineage', 'open_shoulders', 'open_paper_diff',
  'open_training_runner', 'start_training',
]);

// ─── Gate types ──────────────────────────────────────────────────────────────

export type GuardrailSeverity = 'info' | 'warn' | 'block';

export interface GuardrailFinding {
  gate:     string;             // 'impact' / 'param-explosion' / 'cycle' / 'orphan'
  severity: GuardrailSeverity;
  message:  string;
  /** Optional extra context (counts, names) for the UI. */
  details?: Record<string, unknown>;
}

export interface GuardrailReport {
  /** Actions that triggered destructive classification. */
  destructive: AgentAction[];
  /** All other (safe) actions. */
  safe:        AgentAction[];
  /** Components the destructive actions resolve to. */
  targets:     MLComponent[];
  /** Full impact (blast radius) — only present if destructive.length > 0. */
  impact?:     ImpactReport;
  /** All findings across gates. UI should display these in order. */
  findings:    GuardrailFinding[];
  /** True if a preview MUST be shown before applying. */
  needsApproval: boolean;
}

// ─── New gates: param explosion, cycle, orphan ────────────────────────────────

/**
 * Detects "param explosion": when a `replace_model` or a series of
 * `add_component` actions would push estimated weight count up by more than
 * a configurable multiplier. Keeps the user from sleepwalking into a 10×
 * model bloat caused by a misread prompt.
 */
function paramRoughEstimate(c: { type: ComponentType; params?: Record<string, unknown> }): number {
  const p = c.params ?? {};
  const num = (k: string) => typeof p[k] === 'number' ? (p[k] as number) : 0;
  switch (c.type) {
    case 'linear':       return num('inFeatures') * num('outFeatures');
    case 'embedding':    return num('numEmbeddings') * num('embeddingDim');
    case 'conv2d':
    case 'conv1d':
    case 'conv3d':       return num('inChannels') * num('outChannels') * Math.max(1, num('kernelSize')) ** 2;
    case 'multiHeadAttention':
    case 'selfAttention':
    case 'crossAttention':
    case 'attention':
    case 'groupedQueryAttention':
    case 'causalAttention':
                         return 4 * (num('hiddenDim') || num('dModel') || 0) ** 2;
    default:             return 0;
  }
}

function totalParams(comps: Array<{ type: ComponentType; params?: Record<string, unknown> }>): number {
  let sum = 0;
  for (const c of comps) sum += paramRoughEstimate(c);
  return sum;
}

/** Action types that can move the param estimate. Deletes alone can only
 *  shrink it, but they still run in the simulation when they accompany a
 *  growth action so the after-count stays honest. */
const PARAM_GROWTH_ACTIONS: ReadonlySet<string> = new Set([
  'add_component', 'replace_model', 'update_params',
  'scale_params', 'scale_dimensions', 'insert_block',
]);

/** Minimal component stub the simulation (and dimScaling) can operate on. */
type SimComp = MLComponent;

function mkSimComp(id: string, name: string, type: ComponentType, params: Record<string, unknown>): SimComp {
  return {
    id, name, type,
    position: { x: 0, y: 0 },
    params: params as SimComp['params'],
    inputs: [], outputs: [],
  } as SimComp;
}

/**
 * Rough post-action component list: mirrors the executor's semantics
 * (case-insensitive last-wins name lookup, uniqueName collision renaming,
 * fuzzy type normalization, registry default-param merge) closely enough
 * that the param estimate simulates `update_params`, `scale_params`,
 * `scale_dimensions`, and `insert_block` too, not just adds/replace.
 * Precision is not the point; catching 100× factors is.
 */
function simulateComponentsForParams(model: ModelArchitecture, actions: AgentAction[]): SimComp[] | null {
  if (!actions.some(a => PARAM_GROWTH_ACTIONS.has(a.type))) return null;

  let comps: SimComp[] = model.components.map(c => mkSimComp(c.id, c.name, c.type, { ...c.params }));
  let synth = 0;
  const lowerNames = () => new Set(comps.map(c => c.name.toLowerCase()));
  const byNameLast = (name: string): SimComp | undefined => {
    const key = name.toLowerCase();
    let hit: SimComp | undefined;
    for (const c of comps) if (c.name.toLowerCase() === key) hit = c;
    return hit;
  };

  for (const a of actions) {
    switch (a.type) {
      case 'add_component': {
        const t = normalizeComponentType(a.componentType) as ComponentType;
        const def = componentRegistry[t];
        if (!def) break; // executor errors on unknown types; nothing lands
        comps.push(mkSimComp(
          `__pe_${synth++}`,
          uniqueNameIn(a.name ?? def.name, lowerNames()),
          t,
          { ...def.defaultParams, ...(a.params ?? {}) },
        ));
        break;
      }
      case 'replace_model': {
        const next: SimComp[] = [];
        for (const spec of a.components ?? []) {
          if (!spec || !spec.componentType || !spec.name) continue;
          const t = normalizeComponentType(spec.componentType) as ComponentType;
          const def = componentRegistry[t];
          if (!def) continue;
          next.push(mkSimComp(`__pe_${synth++}`, spec.name, t, { ...def.defaultParams, ...(spec.params ?? {}) }));
        }
        comps = next;
        break;
      }
      case 'update_params': {
        const c = byNameLast(a.name);
        if (c) c.params = { ...c.params, ...a.params } as SimComp['params'];
        break;
      }
      case 'scale_params': {
        let re: RegExp | null = null;
        if (a.namePattern) {
          try { re = new RegExp(a.namePattern); } catch { break; }
        }
        const minVal = typeof a.minValue === 'number' ? a.minValue : 1;
        for (const c of comps) {
          if (re && !re.test(c.name)) continue;
          const v = (c.params as Record<string, unknown>)[a.paramKey];
          if (typeof v === 'number' && Number.isFinite(v)) {
            (c.params as Record<string, unknown>)[a.paramKey] = Math.max(minVal, Math.round(v * a.factor));
          }
        }
        break;
      }
      case 'scale_dimensions': {
        try {
          const plan = planDimScale({ ...model, components: comps }, { factor: a.factor, namePattern: a.namePattern });
          applyDimScalePlan(comps, plan);
        } catch { /* estimate only; never block on a planner error */ }
        break;
      }
      case 'insert_block': {
        try {
          const inst = createBlock(a.blockId, `__pe_${synth++}`);
          for (const c of inst.components) {
            comps.push(mkSimComp(c.id, c.name, c.type, { ...c.params }));
          }
        } catch { /* unknown blockId; the executor errors too */ }
        break;
      }
      case 'delete_component': {
        const c = byNameLast(a.name);
        if (c) comps = comps.filter(x => x !== c);
        break;
      }
      case 'delete_components_matching': {
        try {
          const re = new RegExp(a.namePattern);
          comps = comps.filter(c => !re.test(c.name));
        } catch { /* invalid regex; executor errors, nothing lands */ }
        break;
      }
      case 'clear_canvas': {
        comps = [];
        break;
      }
      default:
        break;
    }
  }
  return comps;
}

function gateParamExplosion(
  model: ModelArchitecture,
  actions: AgentAction[],
  thresholdMultiplier = 5,
): GuardrailFinding | null {
  const simulated = simulateComponentsForParams(model, actions);
  if (!simulated) return null;

  const before = totalParams(model.components);
  const after  = totalParams(simulated);
  if (before === 0 || after === 0) return null;
  const ratio = after / before;
  if (ratio < thresholdMultiplier) return null;

  return {
    gate: 'param-explosion',
    severity: ratio >= thresholdMultiplier * 2 ? 'block' : 'warn',
    message: `Estimated params would grow ${ratio.toFixed(1)}× (${formatCount(before)} → ${formatCount(after)}). Confirm this is intentional.`,
    details: { before, after, ratio: Number(ratio.toFixed(2)) },
  };
}

function formatCount(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return String(n);
}

/**
 * Detects cycles introduced by add_connection. NN graphs are nearly always
 * DAGs (RNNs aside, but those are single-node loops handled in the layer
 * type, not the graph). A connection that closes a cycle is almost always
 * a model bug.
 */
function gateCycleIntroduction(
  model: ModelArchitecture,
  actions: AgentAction[],
): GuardrailFinding | null {
  const hasConnAdds = actions.some(a => a.type === 'add_connection');
  if (!hasConnAdds) return null;

  // Resolve names → ids with EXECUTOR semantics: case-insensitive lookup,
  // last definition wins (the executor's name map overwrites duplicates),
  // and same-batch add_component nodes are visible to later add_connection
  // actions (with uniqueName collision renaming applied), so a connection
  // naming a colliding base name binds the OLD node, exactly like the apply.
  const idByLower = new Map<string, string>();
  for (const c of model.components) idByLower.set(c.name.toLowerCase(), c.id);

  const adj = new Map<string, string[]>();
  const nodeIds: string[] = model.components.map(c => c.id);
  for (const id of nodeIds) adj.set(id, []);
  for (const cn of model.connections) adj.get(cn.from)?.push(cn.to);

  const introduced: Array<{ from: string; to: string }> = [];
  let synth = 0;
  for (const a of actions) {
    if (a.type === 'add_component') {
      const resolved = uniqueNameIn(a.name ?? '', new Set(idByLower.keys()));
      const id = `__cyc_${synth++}`;
      idByLower.set(resolved.toLowerCase(), id);
      adj.set(id, []);
      nodeIds.push(id);
      if (a.afterName) {
        const anchor = idByLower.get(a.afterName.toLowerCase());
        if (anchor) {
          // Executor splice: the anchor's FIRST outgoing edge is redirected
          // through the new node (anchor → new → old successor).
          const outs = adj.get(anchor) ?? [];
          const succ = outs.length > 0 ? outs[0] : null;
          if (succ !== null) {
            outs.splice(0, 1);
            adj.get(id)?.push(succ);
          }
          outs.push(id);
        }
      }
      continue;
    }
    if (a.type !== 'add_connection') continue;
    const from = idByLower.get(a.fromName.toLowerCase());
    const to   = idByLower.get(a.toName.toLowerCase());
    if (!from || !to) continue;
    adj.get(from)?.push(to);
    introduced.push({ from: a.fromName, to: a.toName });
  }
  if (introduced.length === 0) return null;

  // DFS cycle check over existing + same-batch synthetic nodes.
  const WHITE = 0, GREY = 1, BLACK = 2;
  const color = new Map<string, number>();
  for (const id of nodeIds) color.set(id, WHITE);
  function dfs(u: string): boolean {
    color.set(u, GREY);
    for (const v of adj.get(u) ?? []) {
      const cv = color.get(v) ?? WHITE;
      if (cv === GREY) return true;
      if (cv === WHITE && dfs(v)) return true;
    }
    color.set(u, BLACK);
    return false;
  }
  let hasCycle = false;
  for (const id of nodeIds) {
    if ((color.get(id) ?? WHITE) === WHITE && dfs(id)) { hasCycle = true; break; }
  }
  if (!hasCycle) return null;

  return {
    gate: 'cycle',
    severity: 'block',
    message: `Proposed connections would introduce a cycle. NN graphs must be acyclic.`,
    details: { introduced },
  };
}

/**
 * Detects shape-level bugs the agent's text can't catch: head_dim divisibility,
 * GQA head/kv ratio, merge-op (add / multiply / concat) parent shape mismatch,
 * explicit linear inFeatures mismatch, and computeOutputShape failures. Diffs
 * against the pre-action baseline so we only flag issues the agent introduces.
 */
function gateShapeInference(
  model: ModelArchitecture,
  actions: AgentAction[],
): GuardrailFinding | null {
  if (actions.length === 0) return null;
  const issues = previewShapeIssues(model, actions);
  if (issues.length === 0) return null;

  const blockingKinds: ReadonlySet<ShapeIssue['kind']> = new Set([
    'head-dim-divisibility',
    'gqa-head-divisibility',
    'merge-shape-mismatch',
    'compute-error',
  ]);
  const blocking = issues.filter(i => blockingKinds.has(i.kind));
  const warning  = issues.filter(i => !blockingKinds.has(i.kind) && i.kind !== 'no-input-shape');
  const info     = issues.filter(i => i.kind === 'no-input-shape');

  const pick = blocking[0] ?? warning[0] ?? info[0];
  if (!pick) return null;

  const severity: GuardrailSeverity = blocking.length > 0 ? 'block'
                                    : warning.length  > 0 ? 'warn'
                                    : 'info';
  const message = issues.length === 1
    ? pick.message
    : `${issues.length} new shape issue${issues.length === 1 ? '' : 's'}. First: ${pick.message}`;

  return {
    gate: 'shape',
    severity,
    message,
    details: { issues },
  };
}

/**
 * Detects orphan layers: `add_component` actions that will land disconnected.
 * That happens when (a) there is no `afterName` and no follow-up
 * `add_connection` references the node, (b) `afterName` doesn't resolve to
 * anything (the executor silently adds the node with zero edges), or (c) the
 * name collides with an existing node so the executor renames it to `name_1`,
 * a follow-up connection naming the ORIGINAL name binds the old node, leaving
 * the new copy dangling. Mirrors the executor's case-insensitive last-wins
 * lookup + uniqueName renaming.
 */
function gateOrphans(model: ModelArchitecture, actions: AgentAction[]): GuardrailFinding | null {
  const known = new Set(model.components.map(c => c.name.toLowerCase()));
  // resolvedLower → display name of same-batch adds still unwired.
  const candidates = new Map<string, string>();
  for (const a of actions) {
    if (a.type === 'add_component') {
      const resolved = uniqueNameIn(a.name ?? '', known);
      // An afterName only wires the node when the executor can resolve it
      // among existing components or earlier same-batch adds.
      const anchored = !!a.afterName && known.has(a.afterName.toLowerCase());
      known.add(resolved.toLowerCase());
      if (!anchored) candidates.set(resolved.toLowerCase(), resolved);
    } else if (a.type === 'add_connection') {
      // Binds whatever node currently owns the name; a renamed `_1` copy is
      // only wired when the connection uses the RESOLVED name.
      candidates.delete(a.fromName.toLowerCase());
      candidates.delete(a.toName.toLowerCase());
    }
  }
  const orphans = [...candidates.values()];
  if (orphans.length === 0) return null;
  return {
    gate: 'orphan',
    severity: 'warn',
    message: `${orphans.length} new component${orphans.length === 1 ? '' : 's'} would land disconnected: ${orphans.slice(0, 4).join(', ')}${orphans.length > 4 ? '…' : ''}.`,
    details: { orphans },
  };
}

/**
 * Single-field param validation for agent edits — the same convention-based
 * ranges/types the inspector shows inline (paramConstraints), so a bad value
 * (dropout 1.5, stride 0, numHeads 0) is caught whether a human or the agent
 * sets it. Cross-field divisibility is already covered by the shape gate.
 */
function gateParamConstraints(actions: AgentAction[]): GuardrailFinding | null {
  const problems: string[] = [];
  // The layer type has to travel with the params: `p` is a probability on a
  // dropout and a norm order on `normalize`, so a name-only check had to skip
  // it entirely and nn.Dropout(p=3.5) sailed through to a GPU.
  const checkParams = (label: string, params: Record<string, unknown> | undefined, componentType?: string) => {
    if (!params) return;
    for (const [k, v] of Object.entries(params)) {
      const err = validateParamValue(k, v as unknown, componentType);
      if (err) problems.push(`${label}.${k}: ${err}`);
    }
  };
  for (const a of actions) {
    if (a.type === 'add_component') {
      checkParams(a.name, a.params, a.componentType);
    } else if (a.type === 'update_params') {
      // update_params names an existing layer rather than a type; the type is
      // resolved by the caller-supplied model when available.
      checkParams(a.name, a.params, undefined);
    } else if (a.type === 'replace_model') {
      // replace_model carries a full component list; its params must pass
      // the same single-field validation as incremental edits.
      for (const comp of a.components ?? []) {
        if (!comp || typeof comp !== 'object') continue;
        checkParams(comp.name, comp.params, (comp as { type?: string }).type);
      }
    }
  }
  if (problems.length === 0) return null;
  return {
    gate: 'param-range',
    severity: 'warn',
    message: problems.length === 1
      ? problems[0]
      : `${problems.length} params out of range. First: ${problems[0]}`,
    details: { problems },
  };
}

// ─── Pipeline ────────────────────────────────────────────────────────────────

export interface GuardrailOptions {
  /** When true, bypass the "needs approval" gate. The findings are still computed. */
  skipPreview?: boolean;
  /** Param-explosion threshold multiplier (default 5×). */
  paramExplosionThreshold?: number;
  /**
   * Additional findings produced outside this synchronous pipeline (e.g.
   * the async plan-coherence verifier). They are appended verbatim and
   * factor into `needsApproval` the same way as the built-in gates.
   */
  extraFindings?: GuardrailFinding[];
}

export function runGuardrails(
  model: ModelArchitecture,
  actions: AgentAction[],
  opts: GuardrailOptions = {},
): GuardrailReport {
  const destructive: AgentAction[] = [];
  const safe:        AgentAction[] = [];
  for (const a of actions) {
    if (DESTRUCTIVE_ACTIONS.has(a.type)) destructive.push(a);
    else safe.push(a);
  }

  // Resolve targets for the impact analysis.
  const targets: MLComponent[] = [];
  for (const a of destructive) {
    if (a.type === 'delete_component') {
      const { resolved } = resolveTargets(model, [a.name]);
      targets.push(...resolved);
    } else if (a.type === 'delete_components_matching' || a.type === 'rename_components_matching') {
      targets.push(...resolveByPattern(model, a.namePattern));
    } else if (a.type === 'clear_canvas' || a.type === 'replace_model') {
      targets.push(...model.components);
    }
  }
  // De-dup by id.
  const dedup = Array.from(new Map(targets.map(t => [t.id, t])).values());

  const findings: GuardrailFinding[] = [];

  // Gate 1: impact / blast radius.
  let impact: ImpactReport | undefined;
  if (destructive.length > 0 && dedup.length > 0) {
    impact = analyzeImpact(model, dedup);
    if (impact.totals.downstream > 4) {
      findings.push({
        gate: 'impact',
        severity: impact.totals.shapeChanging > 0 ? 'warn' : 'info',
        message: `${impact.totals.downstream} downstream layer${impact.totals.downstream === 1 ? '' : 's'} will be affected${impact.totals.shapeChanging > 0 ? ` (${impact.totals.shapeChanging} may reshape)` : ''}.`,
        details: { downstream: impact.totals.downstream, shapeChanging: impact.totals.shapeChanging },
      });
    }
  }

  // Gate 2: param explosion.
  const expl = gateParamExplosion(model, actions, opts.paramExplosionThreshold);
  if (expl) findings.push(expl);

  // Gate 3: cycle introduction.
  const cyc = gateCycleIntroduction(model, actions);
  if (cyc) findings.push(cyc);

  // Gate 4: orphan layers.
  const orph = gateOrphans(model, actions);
  if (orph) findings.push(orph);

  // Gate 5: shape inference (dim mismatch / head_dim / merge mismatch).
  const sh = gateShapeInference(model, actions);
  if (sh) findings.push(sh);

  // Gate 5b: single-field param ranges/types (shared with the inspector).
  const pc = gateParamConstraints(actions);
  if (pc) findings.push(pc);

  // Gate 6 (async-produced, fed in by caller): plan-coherence verifier.
  if (opts.extraFindings && opts.extraFindings.length > 0) {
    for (const f of opts.extraFindings) findings.push(f);
  }

  const hasBlocker = findings.some(f => f.severity === 'block');
  const hasWarn    = findings.some(f => f.severity === 'warn');
  // A destructive action only needs approval if it actually has a blast radius
  // (dedup = the existing components it would destroy/replace). Building a model
  // on an EMPTY/fresh canvas via replace_model destroys nothing, so it should
  // auto-apply rather than nag for approval — otherwise the agent appears to do
  // nothing ("Applied" shown, but diverted to a preview that never lands).
  const destroysSomething = dedup.length > 0;
  // Blockers are NEVER waivable: the skipPreview localStorage flag (or any
  // caller opt-out) must not let a cycle/shape blocker auto-apply silently.
  // skipPreview only suppresses the softer destructive/warn approvals.
  const needsApproval = hasBlocker || (!opts.skipPreview && (destroysSomething || hasWarn));

  return { destructive, safe, targets: dedup, impact, findings, needsApproval };
}

// ─── High-consequence side effects ───────────────────────────────────────────

/**
 * Side-effect actions with real-world consequences beyond the canvas: kick
 * off a training run, pull a remote model, swap the dataset, or mutate
 * cross-session memory. These require explicit user approval even when the
 * plan contains zero store mutations; the classic prompt-injection payoff
 * path is a "harmless" reply that quietly emits one of these. They are
 * approval-requiring rather than canvas-destructive, so they live here as a
 * named set (not a DESTRUCTIVE_ACTIONS entry and not a gate; the preview
 * card renders them via the side-effect finding built in agentPlanPreview).
 */
export function highConsequenceSideEffects(actions: AgentAction[]): AgentAction[] {
  return actions.filter(a =>
    a.type === 'start_training' ||
    a.type === 'use_dataset' ||
    a.type === 'update_user_context' ||
    (a.type === 'open_hf_importer' && !!a.modelId));
}
