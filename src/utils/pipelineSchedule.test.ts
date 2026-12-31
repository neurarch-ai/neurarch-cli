import { describe, it, expect } from 'vitest';
import { scheduleTable, simulatePipeline, simulatedStepTime } from './pipelineSchedule';
import { pipelineStepTime, splitBySchedule, optimalPartition } from './parallelLayout';

describe('scheduleTable', () => {
  for (const [pp, v, m] of [[2, 1, 8], [4, 1, 3], [4, 1, 16], [4, 2, 8], [3, 3, 9], [8, 2, 32]] as const) {
    it(`pp ${pp}, v ${v}, m ${m}: every rank runs one F and one B of every microbatch on every chunk`, () => {
      const t = scheduleTable(pp, v, m);
      expect(t).toHaveLength(pp);
      for (const ops of t) {
        expect(ops).toHaveLength(2 * m * v);
        const keys = new Set(ops.map(o => `${o.kind}${o.chunk}:${o.mb}`));
        expect(keys.size).toBe(2 * m * v);
        for (const o of ops) { expect(o.mb).toBeLessThan(m); expect(o.chunk).toBeLessThan(v); }
      }
    });
  }
  it('1F1B: the first rank warms up with pp - 1 forwards, the last with none', () => {
    const t = scheduleTable(4, 1, 8);
    expect(t[0].slice(0, 4).map(o => o.kind).join('')).toBe('FFFF');
    expect(t[3].slice(0, 2).map(o => o.kind).join('')).toBe('FB');
  });
  it('interleaved needs m divisible by pp', () => {
    expect(() => scheduleTable(4, 2, 6)).toThrow(/divisible/);
  });
});

describe('simulatePipeline against the closed form', () => {
  for (const [pp, v, m] of [[2, 1, 8], [4, 1, 8], [4, 1, 2], [8, 1, 32], [4, 2, 8], [4, 4, 16], [8, 2, 16]] as const) {
    it(`equal stages, pp ${pp}, v ${v}, m ${m}: m x t + (p - 1) x t / v`, () => {
      const st = new Array(pp).fill(10);
      expect(simulatedStepTime(st, m, v)).toBeCloseTo(pipelineStepTime(st, m, v), 9);
    });
  }
  it('1F1B with the last stage the slowest: exactly the closed form', () => {
    for (const st of [[10, 10, 10, 20], [5, 8, 9, 12], [180, 190]]) for (const m of [4, 8, 16]) {
      expect(simulatedStepTime(st, m)).toBeCloseTo(pipelineStepTime(st, m), 9);
    }
  });
  it('1F1B with an earlier stage the slowest: less than the closed form (its fill is overcharged), same slope in m', () => {
    for (const st of [[20, 10, 10, 10], [10, 20, 10, 10], [190, 180]]) {
      expect(simulatedStepTime(st, 8)).toBeLessThan(pipelineStepTime(st, 8) - 1e-9);
      expect(simulatedStepTime(st, 16) - simulatedStepTime(st, 8)).toBeCloseTo(8 * Math.max(...st), 9);
    }
  });
  it('a point-to-point hop adds to the step', () => {
    const f = [[1], [1]], b = [[2], [2]];
    expect(simulatePipeline(f, b, 4, 1, 0.5).stepMs).toBeGreaterThan(simulatePipeline(f, b, 4, 1, 0).stepMs);
  });
});

describe('splitBySchedule', () => {
  const allSplits = (n: number, k: number): number[][] => {
    if (k === 1) return [[n]];
    const out: number[][] = [];
    for (let c = 1; c <= n - k + 1; c++) for (const rest of allSplits(n - c, k - 1)) out.push([c, ...rest]);
    return out;
  };
  const costs = (w: number[], sizes: number[], h0: number, tk: number) => {
    let s = 0;
    return sizes.map((c, i) => { let f = 0; for (let j = s; j < s + c; j++) f += w[j]; s += c; return f + (i === 0 ? h0 : 0) + (i === sizes.length - 1 ? tk : 0); });
  };
  it('finds the fastest contiguous split under the simulated schedule, by brute force', () => {
    let seed = 7;
    const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
    for (let trial = 0; trial < 30; trial++) {
      const n = 6 + Math.floor(rnd() * 8), k = 2 + Math.floor(rnd() * 3), m = [1, 2, 4, 8][trial % 4];
      const w = Array.from({ length: n }, () => 1 + rnd() * 3);
      const h0 = rnd() * 2, tk = rnd() * 8;
      const step = (st: number[]) => simulatedStepTime(st, m);
      const got = splitBySchedule(w, k, h0, tk, step, optimalPartition(w, k, h0, tk)!, m);
      const best = Math.min(...allSplits(n, k).map(s => step(costs(w, s, h0, tk))));
      expect(step(costs(w, got, h0, tk))).toBeCloseTo(best, 9);
    }
  });
  it('keeps the seed on a tie', () => {
    const w = [1, 1, 1, 1];
    expect(splitBySchedule(w, 2, 0, 0, st => pipelineStepTime(st, 4), [2, 2])).toEqual([2, 2]);
  });
});
