import { describe, expect, it } from 'vitest';
import type { ModelArchitecture } from '@/types';
import {
  trainingMemoryFor,
  korthikantiLayerBytes,
  zeroModelStatesGb,
  fewestShardedCards,
  stateBytes,
  flopsBreakdown,
  FLOP_CONVENTION,
  CUDA_CONTEXT_GB,
} from './trainingMemory';

type Spec = [id: string, type: string, params?: Record<string, unknown>];

/** A chain (plus optional extra edges) of components, the way the canvas stores them. */
function graph(nodes: Spec[], extra: Array<[string, string]> = []): ModelArchitecture {
  const components = nodes.map(([id, type, params]) => ({ id, name: id, type, params: params ?? {}, position: { x: 0, y: 0 }, inputs: [], outputs: [] }));
  const edges: Array<[string, string]> = [];
  for (let i = 1; i < nodes.length; i++) edges.push([nodes[i - 1][0], nodes[i][0]]);
  edges.push(...extra);
  return {
    id: 'g', name: 'g',
    components: components as unknown as ModelArchitecture['components'],
    connections: edges.map(([from, to], i) => ({ id: `e${i}`, from, to, fromPort: 'right', toPort: 'left' })) as ModelArchitecture['connections'],
  };
}

/**
 * One transformer layer built the way Korthikanti et al. assume: pre-norm,
 * 16-bit activations, eager attention with dropout on the probabilities, a
 * GELU MLP of width 4h, dropout after attention and after the MLP.
 */
function korthikantiLayer(s: number, h: number, a: number): ModelArchitecture {
  return graph([
    ['in', 'input', { shape: [s, h] }],
    ['ln1', 'layerNorm', { normalizedShape: h }],
    ['attn', 'multiHeadAttention', { embedDim: h, numHeads: a, dropout: 0.1 }],
    ['d1', 'dropout', { p: 0.1 }],
    ['r1', 'add'],
    ['ln2', 'layerNorm', { normalizedShape: h }],
    ['fc1', 'linear', { inFeatures: h, outFeatures: 4 * h }],
    ['act', 'gelu'],
    ['fc2', 'linear', { inFeatures: 4 * h, outFeatures: h }],
    ['d2', 'dropout', { p: 0.1 }],
    ['r2', 'add'],
    ['out', 'output'],
  ], [['in', 'r1'], ['r1', 'r2']]);
}

describe('activations: the per-node replay reduces to the closed form', () => {
  it('matches sbh(34 + 5as/h) on a layer built the way the paper assumes', () => {
    const s = 128, h = 256, a = 4, b = 8;
    const m = trainingMemoryFor(korthikantiLayer(s, h, a), { batchSize: b, precision: 'bf16', optimizer: 'sgd', storesScores: () => true });
    expect(m.savedSumGb * 1e9).toBeCloseTo(korthikantiLayerBytes(s, b, h, a), -2);
  });

  it('drops the 5as/h term under fused attention, which keeps only a log-sum-exp', () => {
    const s = 128, h = 256, a = 4, b = 8;
    const eager = trainingMemoryFor(korthikantiLayer(s, h, a), { batchSize: b, precision: 'bf16', optimizer: 'sgd', storesScores: () => true });
    const fused = trainingMemoryFor(korthikantiLayer(s, h, a), { batchSize: b, precision: 'bf16', optimizer: 'sgd' });
    const scoresBytes = 5 * a * s * s * b;
    const lse = a * s * b * 4;
    expect((eager.savedSumGb - fused.savedSumGb) * 1e9).toBeCloseTo(scoresBytes - lse, -2);
  });

  it('works on a CNN from its propagated shapes, with no transformer assumption', () => {
    const cnn = graph([
      ['in', 'input', { shape: [3, 64, 64] }],
      ['c1', 'conv2d', { inChannels: 3, outChannels: 32, kernelSize: 3, padding: 1 }],
      ['r1', 'relu'],
      ['p1', 'maxpool2d', { kernelSize: 2 }],
      ['f', 'flatten'],
      ['fc', 'linear', { outFeatures: 10 }],
      ['out', 'output'],
    ]);
    const m = trainingMemoryFor(cnn, { batchSize: 64 });
    expect(m.activationsKnown).toBe(true);
    expect(m.fallbackLayers).toBe(0);
    expect(m.activationsGb).toBeGreaterThan(0);
    // The conv's 16-bit input copy, ReLU's output (also the pool's input),
    // the pool's int64 indices: 32x64x64 at 2 B is 0.26 MB per sample.
    expect(m.savedSumGb * 1e9 / 64).toBeGreaterThan(32 * 64 * 64 * 2);
  });
});

describe('peak, not sum', () => {
  const mlp = graph([
    ['in', 'input', { shape: [1024] }],
    ['fc1', 'linear', { outFeatures: 4096 }],
    ['a1', 'relu'],
    ['fc2', 'linear', { outFeatures: 4096 }],
    ['a2', 'relu'],
    ['fc3', 'linear', { outFeatures: 10 }],
    ['out', 'output'],
  ]);

  it('reports three numbers and a peak that is not their naive total', () => {
    const m = trainingMemoryFor(mlp, { batchSize: 256 });
    expect(m.modelStatesGb).toBeGreaterThan(0);
    expect(m.activationsGb).toBeGreaterThan(0);
    expect(m.overheadGb).toBe(CUDA_CONTEXT_GB);
    expect(m.totalGb).toBeCloseTo(m.peakGb + m.overheadGb, 9);
    // Gradients arrive during backward and activations leave, so the peak is
    // below "every state + every saved tensor + every gradient".
    expect(m.peakGb).toBeLessThan(m.modelStatesGb + m.savedSumGb + m.modelStates.weightsGb + m.activationsGb);
  });

  it('grows with the batch, which the old 16 B x 1.3 rule never saw', () => {
    const small = trainingMemoryFor(mlp, { batchSize: 1 });
    const big = trainingMemoryFor(mlp, { batchSize: 4096 });
    expect(big.peakGb).toBeGreaterThan(small.peakGb);
    expect(big.savedSumGb / small.savedSumGb).toBeCloseTo(4096, 6);
    expect(big.modelStatesGb).toBeCloseTo(small.modelStatesGb, 9);
  });

  it('puts the peak at the optimizer step when activations are negligible', () => {
    const wide = graph([['in', 'input', { shape: [8192] }], ['fc', 'linear', { outFeatures: 8192 }], ['out', 'output']]);
    const m = trainingMemoryFor(wide, { batchSize: 1 });
    expect(m.peakAt).toBe('optimizer-step');
    // AdamW over fp32 weights: 16 B resident plus one weight-sized temporary at the step.
    expect(m.peakGb * 1e9 / m.params).toBeCloseTo(20, 1);
  });

  it('counts a tensor two layers save once', () => {
    // ReLU saves its output and the next Linear saves its input: one tensor in fp32-free pure bf16.
    const twoSavers = graph([['in', 'input', { shape: [512] }], ['fc1', 'linear', { outFeatures: 512 }], ['r', 'relu'], ['fc2', 'linear', { outFeatures: 512 }], ['out', 'output']]);
    const m = trainingMemoryFor(twoSavers, { batchSize: 1, precision: 'bf16', optimizer: 'sgd' });
    // in (fc1), relu out (= fc2 input): two 512-wide bf16 tensors.
    expect(m.savedSumGb * 1e9).toBe(2 * 512 * 2);
  });
});

describe('model states by optimizer and precision', () => {
  it('AdamW is 16 B per parameter, SGD with momentum 12, plain SGD 8, pure bf16 Adam 8', () => {
    const b = (p: Parameters<typeof stateBytes>[0], o: Parameters<typeof stateBytes>[1]) => { const x = stateBytes(p, o); return x.weight + x.grad + x.optim; };
    expect(b('bf16-mixed', 'adamw')).toBe(16);
    expect(b('fp32', 'sgd-momentum')).toBe(12);
    expect(b('fp32', 'sgd')).toBe(8);
    expect(b('bf16', 'adam')).toBe(8);
  });

  it('fp32 activations are twice pure bf16 ones', () => {
    const g = graph([['in', 'input', { shape: [256] }], ['fc', 'linear', { outFeatures: 256 }], ['r', 'gelu'], ['out', 'output']]);
    const f32 = trainingMemoryFor(g, { batchSize: 8, precision: 'fp32' });
    const b16 = trainingMemoryFor(g, { batchSize: 8, precision: 'bf16' });
    expect(f32.savedSumGb).toBeCloseTo(2 * b16.savedSumGb, 12);
  });
});

describe('ZeRO / FSDP per-card model states (DeepSpeed estimator formulas)', () => {
  it('ZeRO-2 is 2P + 18P/N and ZeRO-3 is 4 x largest layer + 18P/N', () => {
    const z = zeroModelStatesGb(1e9, 1e8, 8);
    expect(z.zero2Gb).toBeCloseTo(2 + 18 / 8, 9);
    expect(z.zero3Gb).toBeCloseTo(0.4 + 18 / 8, 9);
  });

  it('gives the fewest cards a model too large for one card fits on', () => {
    const huge = graph([['in', 'input', { shape: [65536] }], ['fc', 'linear', { outFeatures: 65536 }], ['fc2', 'linear', { outFeatures: 65536 }], ['out', 'output']]);
    const m = trainingMemoryFor(huge, { batchSize: 1 });
    expect(m.peakGb).toBeGreaterThan(80);
    const fit = fewestShardedCards(m, 80);
    expect(fit).not.toBeNull();
    expect(fit!.perCardGb * 1.15).toBeLessThanOrEqual(80);
    expect(fit!.gpus).toBeGreaterThan(1);
  });
});

describe('FLOPs carry their convention', () => {
  it('reports MACs, forward FLOPs as 2x and training FLOPs as 3x forward', () => {
    const f = flopsBreakdown(1e9);
    expect(f.forwardFlops).toBe(2e9);
    expect(f.trainFlopsPerSample).toBe(6e9);
    expect(f.convention).toBe(FLOP_CONVENTION);
    expect(FLOP_CONVENTION).toMatch(/multiply-add as 2/);
  });
});
