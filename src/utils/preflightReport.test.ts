import { describe, expect, it } from 'vitest';
import { buildPreflightReport, preflightReportToMarkdown, ASSUMED_MFU } from './preflightReport';
import type { ModelArchitecture } from '@/types';

// Two inputs of different sizes feeding an elementwise `add` -> merge mismatch.
// This is the case from the screenshot that only offered "Fix with AI".
const MISMATCH: ModelArchitecture = {
  id: 'mm', name: 'Mismatch',
  components: [
    { id: 'in1', type: 'input', name: 'in1', params: { shape: [8] }, position: { x: 0, y: 0 } } as any,
    { id: 'in2', type: 'input', name: 'in2', params: { shape: [16] }, position: { x: 0, y: 0 } } as any,
    { id: 'add', type: 'add', name: 'add', params: {}, position: { x: 0, y: 0 } } as any,
    { id: 'out', type: 'output', name: 'out', params: {}, position: { x: 0, y: 0 } } as any,
  ],
  connections: [
    { id: 'c1', from: 'in1', to: 'add', fromPort: 'right', toPort: 'left' } as any,
    { id: 'c2', from: 'in2', to: 'add', fromPort: 'right', toPort: 'left' } as any,
    { id: 'c3', from: 'add', to: 'out', fromPort: 'right', toPort: 'left' } as any,
  ],
};

describe('buildPreflightReport: shape findings carry concrete guidance', () => {
  it('an elementwise merge mismatch produces a blocking shape finding with a fix hint', () => {
    const { findings } = buildPreflightReport(MISMATCH);
    const shape = findings.find(f => f.category === 'shapes' && f.severity === 'block');
    expect(shape).toBeDefined();
    // The whole point: there's actionable text, not just a "Fix with AI" fallback.
    expect(shape!.fix && shape!.fix.length).toBeTruthy();
    expect(shape!.fix).toMatch(/same shape|Linear|reshape|upstream/i);
  });

  it('a missing input shape tells the user how to set it', () => {
    const noShape: ModelArchitecture = {
      id: 'ns', name: 'NoShape',
      components: [
        { id: 'in', type: 'input', name: 'in', params: {}, position: { x: 0, y: 0 } } as any,
        { id: 'fc', type: 'linear', name: 'fc', params: { outFeatures: 4 }, position: { x: 0, y: 0 } } as any,
      ],
      connections: [{ id: 'c', from: 'in', to: 'fc', fromPort: 'right', toPort: 'left' } as any],
    };
    const { findings } = buildPreflightReport(noShape);
    const f = findings.find(x => x.title === 'Input shape not set');
    expect(f?.fix).toMatch(/set its shape/i);
  });
});

describe('the workload a sentence stated reaches the price', () => {
  // A conv net over 40 million rows costs what 40 million rows cost. Before
  // this, pre-flight had exactly two sources for that number: a dropped CSV,
  // or the 50,000-row default it labels "(assumed)". Someone deciding whether
  // to pay for a run has neither yet.
  const NET: ModelArchitecture = {
    id: 'n', name: 'n',
    components: [
      { id: 'in',  type: 'input',  name: 'in',  params: { shape: [3, 64, 64] }, position: { x: 0, y: 0 } } as any,
      { id: 'c1',  type: 'conv2d', name: 'c1',  params: { inChannels: 3, outChannels: 32, kernelSize: 3 }, position: { x: 0, y: 1 } } as any,
      { id: 'fl',  type: 'flatten', name: 'fl', params: {}, position: { x: 0, y: 2 } } as any,
      { id: 'fc',  type: 'linear', name: 'fc',  params: { outFeatures: 10 }, position: { x: 0, y: 3 } } as any,
      { id: 'out', type: 'output', name: 'out', params: {}, position: { x: 0, y: 4 } } as any,
    ],
    connections: [
      { id: 'e1', from: 'in', to: 'c1' } as any,
      { id: 'e2', from: 'c1', to: 'fl' } as any,
      { id: 'e3', from: 'fl', to: 'fc' } as any,
      { id: 'e4', from: 'fc', to: 'out' } as any,
    ],
  };

  const costOf = (r: ReturnType<typeof buildPreflightReport>) => r.metrics.estCostUsd;

  it('prices the stated workload and stops calling the number assumed', () => {
    const assumed = buildPreflightReport(NET);
    const stated = buildPreflightReport(NET, { workload: { samples: 40_000_000, source: '40M transactions' } });
    expect(assumed.metrics.samplesAssumed).toBe(true);
    expect(stated.metrics.samplesAssumed).toBe(false);
    expect(costOf(stated)).toBeGreaterThan(costOf(assumed) * 100);
  });

  it('quotes where the number came from, so the reader can disagree with it', () => {
    const note = buildPreflightReport(NET, { workload: { samples: 40_000_000, source: '40M transactions' } })
      .findings.find(f => f.id === 'cost-estimate');
    expect(note?.detail).toContain('40,000,000 samples');
    expect(note?.detail).toContain('from "40M transactions"');
    expect(note?.detail).not.toContain('assumed');
  });

  it('lets a dropped file outrank a sentence', () => {
    // The CSV is the one source that counted rows rather than describing them.
    const r = buildPreflightReport(NET, {
      dataSpec: { samples: 1_000, source: 'csv' },
      workload: { samples: 40_000_000, source: '40M transactions' },
    });
    expect(r.metrics.samplesAssumed).toBe(false);
    expect(r.findings.find(f => f.id === 'cost-estimate')?.detail).toContain('1,000 samples');
  });

  it('writes a four-figure price out in full instead of hiding it', () => {
    // The same silencing bug `trainCost.fmtCost` had, in the other estimator:
    // `toFixed(1)` on 15234.7 is a number nobody reads, and the range where a
    // gate in front of a GPU is worth anything starts about here.
    const heavy: ModelArchitecture = {
      ...NET,
      components: NET.components.map(c => c.id === 'in'
        ? { ...c, params: { shape: [3, 256, 256] } }
        : c.id === 'c1' ? { ...c, params: { inChannels: 3, outChannels: 128, kernelSize: 5 } } : c),
    };
    const big = buildPreflightReport(heavy, { workload: { samples: 2_000_000_000, source: '2 billion impressions' } });
    const title = big.findings.find(f => f.id === 'cost-estimate')?.title ?? '';
    expect(big.metrics.estCostUsd).toBeGreaterThan(1_000);
    expect(title).toMatch(/\$[\d]{1,3},[\d]{3}/);
  });
});

// A traced GPT: `ve_gate` reads x[..., :32] of a 512-wide residual through a
// slice the graph has no node for. The tracer keeps the edge (the value really
// flowed) and marks it `unmodelled-op`. Karpathy's unchanged baseline, which
// trains fine, was refused eight times on exactly this before the hold-back.
function gated(mark: boolean): ModelArchitecture {
  return {
    id: 'g', name: 'Gated',
    components: [
      { id: 'in', type: 'input', name: 'input', params: { shape: [2048] }, position: { x: 0, y: 0 } } as any,
      { id: 'wte', type: 'embedding', name: 'wte', params: { vocabSize: 8192, embeddingDim: 512 }, position: { x: 0, y: 0 } } as any,
      { id: 'gate', type: 'linear', name: 've_gate', params: { inFeatures: 32, outFeatures: 4, bias: false }, position: { x: 0, y: 0 } } as any,
      { id: 'out', type: 'output', name: 'output', params: {}, position: { x: 0, y: 0 } } as any,
    ],
    connections: [
      { id: 'c1', from: 'in', to: 'wte', fromPort: 'bottom', toPort: 'top' } as any,
      { id: 'c2', from: 'wte', to: 'gate', fromPort: 'bottom', toPort: 'top', ...(mark ? { inferred: 'unmodelled-op' } : {}) } as any,
      { id: 'c3', from: 'gate', to: 'out', fromPort: 'bottom', toPort: 'top' } as any,
    ],
  };
}

describe('buildPreflightReport: the hold-back lint applies to inferred edges applies here too', () => {
  it('a linear mismatch downstream of an unmodelled-op edge is not a blocker', () => {
    const { findings } = buildPreflightReport(gated(true));
    expect(findings.filter(f => f.ruleId === 'linear-in-mismatch')).toEqual([]);
  });

  it('the same graph with the edge observed still blocks: the filter is the only difference', () => {
    const { findings } = buildPreflightReport(gated(false));
    expect(findings.some(f => f.ruleId === 'linear-in-mismatch' && f.severity === 'block')).toBe(true);
  });

  it('preflight and lintModelGraph agree on the traced graph', async () => {
    const { lintModelGraph } = await import('./lintGraph');
    const lint = lintModelGraph(gated(true)).filter(f => f.rule === 'linear-in-mismatch');
    const pre = buildPreflightReport(gated(true)).findings.filter(f => f.ruleId === 'linear-in-mismatch');
    expect(pre.length).toBe(lint.length);
  });
});

describe('pre-flight memory: three numbers, at the planned batch', () => {
  const cnn = (): ModelArchitecture => ({
    id: 'cnn', name: 'cnn',
    components: [
      { id: 'i', type: 'input', name: 'in', params: { shape: [3, 224, 224] }, position: { x: 0, y: 0 } } as any,
      { id: 'c', type: 'conv2d', name: 'conv', params: { inChannels: 3, outChannels: 64, kernelSize: 3, padding: 1 }, position: { x: 0, y: 0 } } as any,
      { id: 'r', type: 'relu', name: 'relu', params: {}, position: { x: 0, y: 0 } } as any,
      { id: 'p', type: 'globalAvgPool2d', name: 'gap', params: {}, position: { x: 0, y: 0 } } as any,
      { id: 'f', type: 'flatten', name: 'flat', params: {}, position: { x: 0, y: 0 } } as any,
      { id: 'l', type: 'linear', name: 'fc', params: { outFeatures: 10 }, position: { x: 0, y: 0 } } as any,
      { id: 'o', type: 'output', name: 'out', params: {}, position: { x: 0, y: 0 } } as any,
    ],
    connections: ['i-c', 'c-r', 'r-p', 'p-f', 'f-l', 'l-o'].map((e, k) => {
      const [from, to] = e.split('-');
      return { id: `e${k}`, from, to, fromPort: 'right', toPort: 'left' } as any;
    }),
  });

  it('reports model states, activations and overhead separately', () => {
    const m = buildPreflightReport(cnn(), { plan: { batchSize: 32 } }).metrics.memory!;
    expect(m.modelStatesGb).toBeGreaterThan(0);
    expect(m.activationsGb).toBeGreaterThan(0);
    expect(m.overheadGb).toBe(1);
    expect(m.batchSize).toBe(32);
    expect(m.precision).toBe('bf16-mixed');
    expect(m.optimizer).toBe('adamw');
    expect(m.assumptions).toMatch(/not a measurement/);
  });

  it('a tiny model at a huge batch no longer "fits a T4" just because its weights do', () => {
    // 2K parameters: the old rule (params x 16 B x 1.3) said 0.00004 GB and
    // fit every card at any batch. 64 x 224 x 224 activations at batch 2048 do not.
    const r = buildPreflightReport(cnn(), { plan: { gpu: 'T4 (16GB)', batchSize: 2048 } });
    expect(r.metrics.gpuFits).toBe(false);
    const f = r.findings.find(x => x.id === 'hw-no-fit')!;
    expect(f.detail).toMatch(/Activations at batch 2048 are what push it over/);
    expect(f.detail).toMatch(/model states .* GB, activations .* GB at batch 2048, CUDA context 1\.0 GB/);
    expect(buildPreflightReport(cnn(), { plan: { gpu: 'T4 (16GB)', batchSize: 8 } }).metrics.gpuFits).toBe(true);
  });

  it('the smallest card and the list of cards are read off the same peak', () => {
    const m = buildPreflightReport(cnn(), { plan: { batchSize: 512 } }).metrics;
    expect(m.fitsCards![0]).toBe(m.smallestFitGpu);
    expect(m.memory!.needGb).toBeGreaterThanOrEqual(m.memory!.peakGb + m.memory!.overheadGb);
  });

  it('gives a sharded answer when no single card holds it', () => {
    const huge: ModelArchitecture = {
      id: 'h', name: 'h',
      components: [
        { id: 'i', type: 'input', name: 'in', params: { shape: [65536] }, position: { x: 0, y: 0 } } as any,
        { id: 'a', type: 'linear', name: 'a', params: { outFeatures: 65536 }, position: { x: 0, y: 0 } } as any,
        { id: 'b', type: 'linear', name: 'b', params: { outFeatures: 65536 }, position: { x: 0, y: 0 } } as any,
        { id: 'o', type: 'output', name: 'out', params: {}, position: { x: 0, y: 0 } } as any,
      ],
      connections: [
        { id: 'e1', from: 'i', to: 'a', fromPort: 'right', toPort: 'left' } as any,
        { id: 'e2', from: 'a', to: 'b', fromPort: 'right', toPort: 'left' } as any,
        { id: 'e3', from: 'b', to: 'o', fromPort: 'right', toPort: 'left' } as any,
      ],
    };
    const r = buildPreflightReport(huge);
    expect(r.metrics.smallestFitGpu).toBeNull();
    expect(r.metrics.memory!.shardedFit).not.toBeNull();
    const f = r.findings.find(x => x.id === 'hw-no-fit')!;
    expect(f.detail).toMatch(/Model states alone exceed the card/);
    expect(f.detail).toMatch(/ZeRO-3 \/ FSDP it needs about .* GB per card on \d+ x A100 \(80GB\)/);
    expect(f.detail).toMatch(/DeepSpeed estimator formulas/);
  });

  it('labels FLOPs with their convention in the markdown, instead of printing MACs as FLOPs', () => {
    const md = preflightReportToMarkdown(buildPreflightReport(cnn()));
    expect(md).toMatch(/Forward MACs per sample: .* \(FLOPs = 2 x MACs; training is about 3 x forward FLOPs\)/);
    expect(md).not.toMatch(/^- FLOPs:/m);
    expect(md).toMatch(/Training memory at batch 32: model states/);
  });

  it('states the utilisation the cost assumes', () => {
    const c = buildPreflightReport(cnn()).metrics.compute!;
    expect(c.assumedMfu).toBe(ASSUMED_MFU);
    expect(c.trainFlops).toBeGreaterThan(0);
    expect(c.computeSec).toBeCloseTo(c.trainFlops / (c.peakTflops * 1e12 * c.assumedMfu), 6);
  });
});
