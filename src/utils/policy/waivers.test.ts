/** @vitest-environment node */
/**
 * The expiry matrix follows the shape of Trivy's pkg/result testdata
 * (.trivyignore.yaml: path-scoped, purl-scoped, already-expired and aliased
 * entries under one pinned clock), rewritten for model / path / cluster scopes
 * and for the one place this engine differs: nothing is ever permanent.
 */
import { describe, it, expect } from 'vitest';
import { resolveWaivers, matchWaiver, addDays, globToRegExp, waiverKey, DEFAULT_WAIVER_DAYS, type WaiverDeps } from './waivers';
import type { Finding, WaiverInput } from './types';

const at = (d: string): WaiverDeps => ({ now: () => new Date(`${d}T12:00:00Z`) });
const W = (o: Partial<WaiverInput>): WaiverInput => ({ rule: 'layout/tp-heads', owner: '@a', reason: 'r', origin: { kind: 'policy', file: '.neurarch.yml', line: 5 }, ...o });
const F = (o: Partial<Finding> = {}): Finding => ({ checker: 'layout', rule: 'layout/tp-heads', severity: 'block', title: 't', model: 'Qwen/Qwen3-8B', path: 'deploy/launch.sh', ...o });

describe('expiry with a pinned clock', () => {
  const inputs = [
    W({ created: '2026-01-01', expires: '2026-01-31' }),                       // 0 long expired
    W({ created: '2026-10-01', expires: '2026-10-18' }),                       // 1 expires today: still in force
    W({ created: '2026-10-01', expires: '2026-10-17' }),                       // 2 expired yesterday
    W({ created: '2026-10-01', expires: '2027-01-01' }),                       // 3 in force
    W({ created: '2026-10-01' }),                                              // 4 no expiry -> 2026-10-31
    W({ created: '2026-09-01' }),                                              // 5 no expiry -> 2026-10-01, expired
    W({ created: '2026-10-01', expires: '31/12/2026' }),                       // 6 unreadable -> 2026-10-31
    W({ created: '2026-10-01', expires: '2026-02-30' }),                       // 7 not a date -> 2026-10-31
    W({ created: '2026-10-01', expires: '2026-09-01' }),                       // 8 before created -> 2026-10-31
  ];
  const { waivers, findings } = resolveWaivers(inputs, at('2026-10-18'));

  it('in force through the whole expiry day, expired the day after', () => {
    expect(waivers.map((w) => w.expired)).toEqual([true, false, true, false, false, true, false, false, false]);
  });
  it('no expiry, or one that cannot be read, is created + 30 days: never forever', () => {
    expect(DEFAULT_WAIVER_DAYS).toBe(30);
    expect(waivers.slice(4).map((w) => [w.expires, w.expiresSource])).toEqual([
      ['2026-10-31', 'defaulted'], ['2026-10-01', 'defaulted'], ['2026-10-31', 'defaulted'], ['2026-10-31', 'defaulted'], ['2026-10-31', 'defaulted'],
    ]);
    expect(findings.filter((f) => f.rule === 'policy/waiver-expiry-defaulted')).toHaveLength(5);
  });
  it('every expired waiver is a finding of its own, pointing at its line', () => {
    const exp = findings.filter((f) => f.rule === 'policy/waiver-expired');
    expect(exp).toHaveLength(3);
    expect(exp[0]).toMatchObject({ severity: 'warn', path: '.neurarch.yml', line: 5 });
    expect(exp[0].title).toMatch(/expired on 2026-01-31/);
  });
  it('an expired waiver does not apply; an in-force one does', () => {
    expect(matchWaiver([waivers[0]], F(), {})).toBeUndefined();
    expect(matchWaiver([waivers[1]], F(), {})).toBe(waivers[1]);
  });
});

describe('a written expiry in the past with no written created', () => {
  it('is expired, not revived as created + 30 days from a derived created date', () => {
    for (const deps of [at('2026-11-29'), { ...at('2026-11-29'), createdFromBlame: () => '2026-11-20' }, { ...at('2026-11-29'), firstSeen: () => '2026-11-25' }]) {
      const { waivers, findings } = resolveWaivers([W({ expires: '2026-01-01' })], deps);
      expect([waivers[0].expires, waivers[0].expiresSource, waivers[0].expired]).toEqual(['2026-01-01', 'written', true]);
      expect(findings.some((f) => f.rule === 'policy/waiver-expiry-defaulted')).toBe(false);
      expect(findings.find((f) => f.rule === 'policy/waiver-expired')?.title).toMatch(/expired on 2026-01-01/);
      expect(matchWaiver(waivers, F(), {})).toBeUndefined();
    }
  });
});

describe('created: written, else git blame, else first seen, else today (recorded)', () => {
  it('git blame wins over the store', () => {
    const { waivers } = resolveWaivers([W({})], { ...at('2026-10-18'), createdFromBlame: () => '2026-10-02', firstSeen: () => '2026-10-10' });
    expect([waivers[0].created, waivers[0].createdSource, waivers[0].expires]).toEqual(['2026-10-02', 'git-blame', '2026-11-01']);
  });
  it('first seen when there is no blame (an uncommitted line)', () => {
    const { waivers } = resolveWaivers([W({})], { ...at('2026-10-18'), createdFromBlame: () => null, firstSeen: () => '2026-10-10' });
    expect([waivers[0].created, waivers[0].createdSource]).toEqual(['2026-10-10', 'first-seen']);
  });
  it('today, recorded, and the recorded date does not move on the next run', () => {
    const store: Record<string, string> = {};
    const deps = (d: string): WaiverDeps => ({ ...at(d), firstSeen: (k) => store[k] ?? null, recordFirstSeen: (k, v) => { store[k] = v; } });
    const first = resolveWaivers([W({})], deps('2026-10-18')).waivers[0];
    expect([first.created, first.createdSource, first.expires]).toEqual(['2026-10-18', 'today', '2026-11-17']);
    const later = resolveWaivers([W({})], deps('2026-12-01')).waivers[0];
    expect([later.created, later.createdSource, later.expired]).toEqual(['2026-10-18', 'first-seen', true]);
  });
  it('an unreadable created is ignored, said, and the next source is used', () => {
    const { waivers, findings } = resolveWaivers([W({ created: 'yesterday' })], { ...at('2026-10-18'), createdFromBlame: () => '2026-10-05' });
    expect(waivers[0].createdSource).toBe('git-blame');
    expect(waivers[0].invalid).toBeUndefined();
    expect(findings.find((f) => f.rule === 'policy/waiver-invalid')?.title).toMatch(/created "yesterday" is not a YYYY-MM-DD date/);
  });
});

describe('owner and reason', () => {
  it('a waiver with no owner or no reason does not apply, and says which', () => {
    const { waivers, findings } = resolveWaivers([W({ owner: undefined, created: '2026-10-01' }), W({ reason: '  ', created: '2026-10-01' })], at('2026-10-18'));
    expect(waivers.map((w) => w.invalid)).toEqual(['no owner', 'no reason']);
    expect(matchWaiver(waivers, F(), {})).toBeUndefined();
    expect(findings.filter((f) => f.rule === 'policy/waiver-invalid').map((f) => f.severity)).toEqual(['warn', 'warn']);
  });
});

describe('scope', () => {
  const { waivers } = resolveWaivers([
    W({ rule: 'serve/context-over-derived', model: 'Qwen/*', created: '2026-10-01' }),
    W({ rule: 'layout/*', path: 'experiments/**', created: '2026-10-01' }),
    W({ rule: 'memory/training-peak-over-card', cluster: 'dev-*', created: '2026-10-01' }),
    W({ rule: 'data-fit/seq-over-positions', origin: { kind: 'inline', file: 'deploy/launch.sh', line: 2 }, created: '2026-10-01' }),
  ], at('2026-10-18'));
  it('model glob', () => {
    expect(matchWaiver(waivers, F({ rule: 'serve/context-over-derived', model: 'Qwen/Qwen3-8B' }), {})).toBe(waivers[0]);
    expect(matchWaiver(waivers, F({ rule: 'serve/context-over-derived', model: 'meta-llama/Llama-3.1-8B' }), {})).toBeUndefined();
  });
  it('path glob and a namespace wildcard rule', () => {
    expect(matchWaiver(waivers, F({ path: 'experiments/a/b/launch.sh' }), {})).toBe(waivers[1]);
    expect(matchWaiver(waivers, F({ path: 'deploy/launch.sh' }), {})).toBeUndefined();
    expect(matchWaiver(waivers, F({ path: undefined }), {})).toBeUndefined();
  });
  it('cluster glob: no cluster named, no match', () => {
    const f = F({ checker: 'memory', rule: 'memory/training-peak-over-card' });
    expect(matchWaiver(waivers, f, { cluster: 'dev-a100' })).toBe(waivers[2]);
    expect(matchWaiver(waivers, f, { cluster: 'prod' })).toBeUndefined();
    expect(matchWaiver(waivers, f, {})).toBeUndefined();
  });
  it('an inline waiver covers only runs checked from its own file', () => {
    const f = F({ checker: 'data-fit', rule: 'data-fit/seq-over-positions' });
    expect(matchWaiver(waivers, f, {})).toBe(waivers[3]);
    expect(matchWaiver(waivers, { ...f, path: 'other.sh' }, {})).toBeUndefined();
  });
  it('policy findings are never waivable: a waiver that hides its own expiry is permanent again', () => {
    const { waivers: ws } = resolveWaivers([W({ rule: 'policy/waiver-expired', created: '2026-10-01' })], at('2026-10-18'));
    expect(matchWaiver(ws, F({ checker: 'policy', rule: 'policy/waiver-expired' }), {})).toBeUndefined();
  });
});

describe('helpers', () => {
  it('addDays crosses months and leap days', () => {
    expect(addDays('2028-02-15', 30)).toBe('2028-03-16');
    expect(addDays('2026-12-15', 30)).toBe('2027-01-14');
  });
  it('globs', () => {
    expect(globToRegExp('Qwen/*').test('Qwen/Qwen3-8B')).toBe(true);
    expect(globToRegExp('Qwen/*').test('Qwen/a/b')).toBe(false);
    expect(globToRegExp('deploy/**').test('deploy/x/y.sh')).toBe(true);
    expect(globToRegExp('**/launch.sh').test('launch.sh')).toBe(true);
    expect(globToRegExp('model.v?.json').test('model.v1.json')).toBe(true);
  });
  it('a waiver key ignores dates, so editing the expiry is a renewal, not a new waiver', () => {
    expect(waiverKey(W({ expires: '2026-01-01' }))).toBe(waiverKey(W({ expires: '2027-01-01' })));
    expect(waiverKey(W({}))).not.toBe(waiverKey(W({ model: 'x' })));
  });
});
