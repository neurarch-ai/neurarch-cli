/** @vitest-environment node */
import { describe, it, expect } from 'vitest';
import { evaluate, levelFor } from './evaluate';
import { findingFingerprint, mergeBaseline, readBaseline } from './baseline';
import { budgetFindings, cardMatches, memoryFindings, resolveCard, fromLayout, fromServe, fromDataFit, fromChangeGate, fromLint } from './adapters';
import type { Finding, Policy } from './types';

const clock = { now: () => new Date('2026-10-18T09:00:00Z') };
const policy = (o: Partial<Policy> = {}): Policy => ({ version: 1, defaults: {}, rules: {}, budget: {}, engines: [], waivers: [], renamed_rules: {}, presets: [], file: '.neurarch.yml', ...o });
const F = (rule: string, severity: Finding['severity'] = 'block', o: Partial<Finding> = {}): Finding => ({ checker: rule.split('/')[0] as Finding['checker'], rule, severity, title: `${rule} at 3 GB`, model: 'm', ...o });

describe('levels', () => {
  it('an exact id sets the level; a wildcard re-levels warnings and blocks, never info', () => {
    const rules = { 'layout/tp-heads': 'warn', 'memory/*': 'block', '*': 'warn', 'serve/gpus-idle': 'block' } as const;
    expect(levelFor(rules, F('layout/tp-heads'))).toBe('warn');
    expect(levelFor(rules, F('memory/training-peak-borderline', 'warn'))).toBe('block');
    expect(levelFor(rules, F('serve/tp-heads'))).toBe('warn');
    expect(levelFor(rules, F('serve/moe-no-ep', 'info'))).toBe('info');
    expect(levelFor(rules, F('serve/gpus-idle', 'info'))).toBe('block');
    expect(levelFor(undefined, F('x/y', 'warn'))).toBe('warn');
  });
});

describe('evaluate', () => {
  it('without a policy, the checkers decide', () => {
    const ev = evaluate({ findings: [F('layout/tp-heads'), F('layout/pipeline-bubble', 'warn')], ctx: {} }, clock);
    expect(ev.exitCode).toBe(1);
    expect(ev.counts).toMatchObject({ gating: 1, total: 2 });
  });
  it('off, downgraded, waived: nothing gates', () => {
    const p = policy({
      rules: { 'layout/tp-heads': 'warn', 'layout/stage-memory': 'off' },
      waivers: [{ rule: 'serve/tp-heads', owner: '@a', reason: 'known', created: '2026-10-01', expires: '2026-11-01', origin: { kind: 'policy', file: '.neurarch.yml', line: 9 } }],
    });
    const ev = evaluate({ policy: p, findings: [F('layout/tp-heads'), F('layout/stage-memory'), F('serve/tp-heads')], ctx: { model: 'm' } }, clock);
    expect(ev.exitCode).toBe(0);
    expect(ev.judged.map((j) => [j.rule, j.effective, !!j.waiver, j.gates])).toEqual([
      ['layout/tp-heads', 'warn', false, false],
      ['layout/stage-memory', 'off', false, false],
      ['serve/tp-heads', 'block', true, false],
    ]);
    expect(ev.judged[2].waiver).toMatchObject({ owner: '@a', reason: 'known', expires: '2026-11-01', line: 9 });
  });
  it('an expired waiver brings the finding back and adds its own', () => {
    const p = policy({ waivers: [{ rule: 'serve/tp-heads', owner: '@a', reason: 'known', created: '2026-09-01', expires: '2026-10-01', origin: { kind: 'policy', file: '.neurarch.yml', line: 9 } }] });
    const ev = evaluate({ policy: p, findings: [F('serve/tp-heads')], ctx: {} }, clock);
    expect(ev.exitCode).toBe(1);
    expect(ev.judged.map((j) => j.rule)).toEqual(['serve/tp-heads', 'policy/waiver-expired']);
  });
  it('strict promotes the expiry itself to a block', () => {
    const p = policy({ rules: { 'policy/waiver-expired': 'block' }, waivers: [{ rule: 'serve/tp-heads', owner: '@a', reason: 'r', created: '2026-09-01', expires: '2026-10-01', origin: { kind: 'policy' } }] });
    const ev = evaluate({ policy: p, findings: [], ctx: {} }, clock);
    expect(ev.judged).toEqual([expect.objectContaining({ rule: 'policy/waiver-expired', gates: true })]);
  });
});

describe('baseline', () => {
  it('a fingerprint ignores numbers and whitespace, not the rule, model or file', () => {
    const a = F('layout/stage-memory', 'block', { title: 'Stage 3 does not fit H100: 85.2 GB per GPU' });
    expect(findingFingerprint(a)).toBe(findingFingerprint({ ...a, title: 'Stage 3 does not fit H100:  91.0 GB per GPU' }));
    expect(findingFingerprint(a)).not.toBe(findingFingerprint({ ...a, model: 'other' }));
    expect(findingFingerprint(a)).not.toBe(findingFingerprint({ ...a, path: 'b.sh' }));
    expect(findingFingerprint(a)).not.toBe(findingFingerprint({ ...a, rule: 'layout/stage-memory-borderline' }));
  });
  it('existing findings stop gating; new ones still gate; --all is a display choice only', () => {
    const old = F('layout/tp-heads');
    const b = mergeBaseline(undefined, [old], [], '2026-10-01');
    const ev = evaluate({ findings: [old, F('layout/tp-ffn')], baseline: b, ctx: {} }, clock);
    expect(ev.judged.map((j) => [j.rule, j.baseline, j.gates])).toEqual([['layout/tp-heads', 'existing', false], ['layout/tp-ffn', 'new', true]]);
    expect(ev.exitCode).toBe(1);
    expect(evaluate({ findings: [old], baseline: b, ctx: {} }, clock).exitCode).toBe(0);
  });
  it('a policy finding is never hidden by the baseline', () => {
    const p = policy({ waivers: [{ rule: 'serve/x', owner: 'o', reason: 'r', created: '2026-01-01', expires: '2026-02-01', origin: { kind: 'policy' } }] });
    const first = evaluate({ policy: p, findings: [], ctx: {} }, clock);
    const b = mergeBaseline(undefined, first.judged, [], '2026-10-18');
    const again = evaluate({ policy: p, findings: [], baseline: b, ctx: {} }, clock);
    expect(again.judged[0].rule).toBe('policy/waiver-expired');
    expect(again.judged[0].baseline).toBeUndefined();
    expect(again.judged[0].gates).toBe(false); // warn by default
  });
  it('a re-baseline replaces the scopes that ran and keeps the rest', () => {
    const a = F('layout/tp-heads', 'block', { model: 'A' });
    const s = F('serve/tp-heads', 'block', { model: 'A' });
    const b1 = mergeBaseline(undefined, [a, s], [], '2026-10-01');
    const b2 = mergeBaseline(b1, [], [{ checker: 'layout', model: 'A' }], '2026-10-02');
    expect(b2.findings.map((e) => e.rule)).toEqual(['serve/tp-heads']);
    expect(readBaseline(JSON.stringify(b2)).baseline).toEqual(b2);
    expect(readBaseline('{"version":2}').error).toMatch(/not a neurarch baseline/);
  });
});

describe('adapters', () => {
  const ctx = { model: 'Qwen/Qwen3-8B', path: 'launch.sh' };
  it('carry each checker through with a namespace and nothing re-decided', () => {
    expect(fromLayout({ findings: [{ rule: 'tp-heads', severity: 'block', title: 't', detail: 'd', fix: 'f' }] }, ctx)[0]).toEqual({ checker: 'layout', rule: 'layout/tp-heads', severity: 'block', title: 't', detail: 'd', fix: 'f', ...ctx });
    expect(fromServe({ findings: [{ rule: 'rope-static', severity: 'info', title: 't' }] }, ctx)[0].rule).toBe('serve/rope-static');
    expect(fromDataFit({ findings: [{ rule: 'seq-over-positions', severity: 'block', title: 't' }] }, ctx)[0].rule).toBe('data-fit/seq-over-positions');
    expect(fromLint([{ rule: 'shape', message: 'm', severity: 'warn' }, { rule: 'ok', message: 'p', severity: 'pass' }], ctx)).toHaveLength(1);
    expect(fromChangeGate({ blockers: [{ title: 'change: GPU dispatch is not allowed for this change (allow_gpu: false)' }], warnings: [{ title: 'change: x', rule: 'adapter-rank' }] }, ctx).map((f) => [f.rule, f.severity, f.title]))
      .toEqual([['change/gpu-not-allowed', 'block', 'GPU dispatch is not allowed for this change (allow_gpu: false)'], ['change/adapter-rank', 'warn', 'x']]);
  });
  const CARDS = [{ name: 'T4 (16GB)', gb: 16, id: 't4' }, { name: 'A10G (24GB)', gb: 24, id: 'a10g' }, { name: 'A100 (40GB)', gb: 40, id: 'a100-40g' }, { name: 'A100 (80GB)', gb: 80, id: 'a100-80g' }, { name: 'H100 (80GB)', gb: 80, id: 'h100-sxm' }];
  it('card names match as tokens: a10 is not a100, a100 is ambiguous for a single card', () => {
    expect(cardMatches('a100', 'A100 (80GB)')).toBe(true);
    expect(cardMatches('a100-80g', 'A100-80GB')).toBe(true);
    expect(cardMatches('a10', 'A100 (80GB)')).toBe(false);
    expect(cardMatches('h100', 'H100:8')).toBe(true);
    expect(resolveCard('a100', CARDS)).toBeUndefined();
    expect(resolveCard('h100', CARDS)?.gb).toBe(80);
  });
  it('memory: over the named card blocks, between estimate and upper bound warns, at the policy headroom', () => {
    expect(memoryFindings({ kind: 'training', peakGb: 20, upperGb: 26 }, { gpu: 't4', cards: CARDS }, ctx)[0]).toMatchObject({ rule: 'memory/training-peak-over-card', severity: 'block' });
    expect(memoryFindings({ kind: 'training', peakGb: 19, upperGb: 24 }, { gpu: 'a10g', cards: CARDS }, ctx)[0]).toMatchObject({ rule: 'memory/training-peak-borderline', severity: 'warn' });
    expect(memoryFindings({ kind: 'training', peakGb: 19 }, { gpu: 'a10g', cards: CARDS }, ctx)).toEqual([]);
    expect(memoryFindings({ kind: 'training', peakGb: 19 }, { gpu: 'a10g', cards: CARDS, headroom: 1.3 }, ctx)).toHaveLength(1);
    expect(memoryFindings({ kind: 'inference', peakGb: 50 }, { fleet: ['t4', 'a10g', 'a100-40g'], cards: CARDS }, ctx)[0].rule).toBe('memory/inference-peak-over-fleet');
    expect(memoryFindings({ kind: 'inference', peakGb: 30 }, { fleet: ['t4', 'a100-40g'], cards: CARDS }, ctx)).toEqual([]);
  });
  it('budget lines: a missing fact is not checked', () => {
    const p = policy({ budget: { max_params: 1e9, max_cost_per_run_usd: 50, cards_allowed: ['a100', 'h100'] }, engines: ['vllm'] });
    const out = budgetFindings(p, [{ params: 8e9, estCostUsd: 80, cards: ['T4 (16GB)'], engine: 'sglang' }], ctx);
    expect(out.map((f) => f.rule)).toEqual(['budget/max-params', 'budget/max-cost-per-run', 'budget/card-not-allowed', 'budget/engine-not-allowed']);
    expect(budgetFindings(p, [{ cards: ['H100:8'] }], ctx)).toEqual([]);
    expect(budgetFindings(undefined, [{ params: 8e9 }], ctx)).toEqual([]);
  });
});
