import { describe, it, expect } from 'vitest';
import {
  paramConstraint,
  prettyParamLabel,
  numberInputAttrs,
  validateParamValue,
  crossFieldParamIssues,
} from './paramConstraints';

describe('paramConstraints', () => {
  it('normalizes camelCase and snake_case to the same rule', () => {
    expect(paramConstraint('numHeads')).toEqual(paramConstraint('num_heads'));
    expect(paramConstraint('numHeads')?.min).toBe(1);
  });

  it('prettifies labels', () => {
    expect(prettyParamLabel('numHeads')).toBe('Num Heads');
    expect(prettyParamLabel('embed_dim')).toBe('Embed Dim');
    expect(prettyParamLabel('kernelSize')).toBe('Kernel Size');
  });

  it('validates integer / range constraints', () => {
    expect(validateParamValue('numHeads', 8)).toBeNull();
    expect(validateParamValue('numHeads', 0)).toMatch(/≥ 1/);
    expect(validateParamValue('numHeads', 2.5)).toMatch(/whole number/);
    expect(validateParamValue('dropout', 0.5)).toBeNull();
    expect(validateParamValue('dropout', 1.5)).toMatch(/≤ 1/);
    expect(validateParamValue('dropout', -0.1)).toMatch(/≥ 0/);
  });

  it('ignores unknown params and hyperparameter bindings', () => {
    expect(validateParamValue('someWeirdParam', 999)).toBeNull();
    expect(validateParamValue('numHeads', '$myVar')).toBeNull();
    expect(validateParamValue('numHeads', '')).toBeNull();
  });

  it('exposes number input attrs', () => {
    expect(numberInputAttrs('numHeads')).toEqual({ min: 1, max: undefined, step: 1 });
    expect(numberInputAttrs('dropout')).toEqual({ min: 0, max: 1, step: 0.05 });
    expect(numberInputAttrs('unknown')).toEqual({});
  });

  it('flags cross-field divisibility on both sides', () => {
    const bad = crossFieldParamIssues({ numHeads: 6, embedDim: 512 });
    expect(bad.numHeads).toBeDefined();
    expect(bad.embedDim).toBeDefined();
    expect(crossFieldParamIssues({ numHeads: 8, embedDim: 512 })).toEqual({});
  });

  it('flags GQA head/kv divisibility', () => {
    const bad = crossFieldParamIssues({ numHeads: 12, numKVHeads: 5 });
    expect(bad.numKVHeads).toMatch(/divisible/);
    expect(crossFieldParamIssues({ numHeads: 12, numKVHeads: 4 })).toEqual({});
  });
});

// ── Layer-scoped params ────────────────────────────────────────────────────
// `p` is a probability on dropout layers and a norm order on `normalize`, so
// the name-keyed table deliberately skipped it — which left the REAL dropout
// param unvalidated: nn.Dropout(p=3.5) raises at construction, i.e. once a GPU
// is already running, which is exactly what this table exists to prevent.
describe('params whose range depends on the layer', () => {
  it('rejects an out-of-range dropout probability when the type is known', () => {
    expect(validateParamValue('p', 3.5, 'dropout')).toBeTruthy();
    expect(validateParamValue('p', -0.1, 'dropout2d')).toBeTruthy();
  });

  it('accepts a valid dropout probability', () => {
    expect(validateParamValue('p', 0.5, 'dropout')).toBeNull();
    expect(validateParamValue('p', 0, 'dropout')).toBeNull();
    expect(validateParamValue('p', 1, 'dropout')).toBeNull();
  });

  it('leaves p alone where it means a norm order, not a probability', () => {
    // normalize's p=2 is the L2 norm; flagging it as ">1" would be wrong.
    expect(validateParamValue('p', 2, 'normalize')).toBeNull();
    expect(validateParamValue('p', 2)).toBeNull();
  });
});
