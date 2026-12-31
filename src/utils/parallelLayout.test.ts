import { describe, it, expect } from 'vitest';
import type { ModelArchitecture } from '../types';
import { convertHFConfigToModel, normalizeAndAugmentConfig } from './hfModelLoader';
import {
  checkParallelLayout, readLayout, readHistogram, blocksOf, geometryOf, optimalPartition, evenSplit,
  bubbleFraction, microbatchesForBubble, seqImbalance, resolveLayoutGpu, renderLayoutText, pipelineStepTime,
  type ParallelLayout,
} from './parallelLayout';

/** A graph built offline from a config, by the same path `graphOfFacts` takes for a Hub id. */
function fromConfig(id: string, config: Record<string, unknown>): ModelArchitecture {
  return {
    id, name: id,
    ...convertHFConfigToModel(id, normalizeAndAugmentConfig({ ...config, _configSource: 'config' } as never, id)),
    createdAt: '', updatedAt: '',
  } as ModelArchitecture;
}

/** Llama-3.1-8B geometry: 32 blocks, GQA 32/8, FFN 14336, 128k vocab, untied head. */
const LLAMA = fromConfig('test/llama-like-8b', {
  model_type: 'llama', architectures: ['LlamaForCausalLM'],
  vocab_size: 128256, hidden_size: 4096, intermediate_size: 14336, num_hidden_layers: 32,
  num_attention_heads: 32, num_key_value_heads: 8, max_position_embeddings: 131072,
  rms_norm_eps: 1e-5, rope_theta: 500000, tie_word_embeddings: false, hidden_act: 'silu',
});

const BASE: ParallelLayout = { tp: 4, pp: 4, dp: 8, microBatch: 1, globalBatch: 512, seqLen: 4096, gpu: 'h100' };
const rules = (r: ReturnType<typeof checkParallelLayout>, sev?: string) => r.findings.filter(f => !sev || f.severity === sev).map(f => f.rule);

describe('reading the graph', () => {
  it('finds 32 blocks, the embedding before them and the head after', () => {
    const s = blocksOf(LLAMA)!;
    expect(s.method).toBe('numbered-names');
    expect(s.blocks).toHaveLength(32);
    expect(s.pre.some(c => c.type === 'embedding')).toBe(true);
    expect(s.post.some(c => c.type === 'linear')).toBe(true);
  });
  it('reads heads, KV heads, hidden and FFN width off the layers', () => {
    expect(geometryOf(LLAMA)).toMatchObject({ numHeads: 32, numKVHeads: 8, hidden: 4096, ffn: 14336, vocab: 128256, numExperts: null });
  });
  it('skips the balance check, with a reason, on a graph with no repeated blocks', () => {
    const tiny: ModelArchitecture = {
      id: 't', name: 't', createdAt: '', updatedAt: '',
      components: [
        { id: 'i', type: 'input', name: 'in', position: { x: 0, y: 0 }, params: { shape: [16] } },
        { id: 'f', type: 'linear', name: 'fc', position: { x: 0, y: 0 }, params: { inFeatures: 16, outFeatures: 4 } },
      ],
      connections: [{ id: 'e', from: 'i', to: 'f' }],
    } as unknown as ModelArchitecture;
    const r = checkParallelLayout(tiny, { tp: 1, pp: 2, dp: 1, microBatch: 1, seqLen: 16 });
    expect(r.stages).toEqual([]);
    expect(r.skipped.map(s => s.check)).toContain('stage-balance');
  });
});

describe('1. legality', () => {
  it('a clean layout has no blocking finding', () => {
    expect(rules(checkParallelLayout(LLAMA, BASE), 'block')).toEqual([]);
  });
  it('world size must equal numGpus', () => {
    const r = checkParallelLayout(LLAMA, { ...BASE, numGpus: 64 });
    expect(rules(r, 'block')).toContain('world-size');
    expect(checkParallelLayout(LLAMA, { ...BASE, numGpus: 128 }).checked).toContain('world-size');
    expect(rules(checkParallelLayout(LLAMA, { ...BASE, numGpus: 128 }), 'block')).toEqual([]);
  });
  it('TP must divide the heads', () => {
    expect(rules(checkParallelLayout(LLAMA, { ...BASE, tp: 3 }), 'block')).toEqual(expect.arrayContaining(['tp-heads', 'tp-hidden']));
  });
  it('TP past the KV heads warns about replication; TP past a node warns', () => {
    const r = checkParallelLayout(LLAMA, { ...BASE, tp: 16, globalBatch: 256, dp: 2 });
    expect(rules(r, 'warn')).toEqual(expect.arrayContaining(['tp-kv-replicated', 'tp-crosses-node']));
    expect(rules(r, 'block')).not.toContain('tp-kv-heads');
  });
  it('PP cannot exceed the blocks, and an explicit split must sum to them', () => {
    expect(rules(checkParallelLayout(LLAMA, { ...BASE, pp: 33 }), 'block')).toContain('pp-over-blocks');
    expect(rules(checkParallelLayout(LLAMA, { ...BASE, layersPerStage: [8, 8, 8, 7] }), 'block')).toContain('layers-per-stage');
    expect(rules(checkParallelLayout(LLAMA, { ...BASE, layersPerStage: [8, 8, 16] }), 'block')).toContain('layers-per-stage');
    expect(rules(checkParallelLayout(LLAMA, { ...BASE, layersPerStage: [9, 9, 8, 6] }), 'block')).toEqual([]);
  });
  it('an uneven default split is a warning, not a crash', () => {
    const r = checkParallelLayout(LLAMA, { ...BASE, pp: 5, globalBatch: 520, dp: 8 });
    expect(rules(r, 'warn')).toContain('uneven-default-split');
    expect(r.resolved.layersPerStage).toEqual([7, 7, 6, 6, 6]);
  });
  it('global batch = micro x grad-accum x dp', () => {
    expect(rules(checkParallelLayout(LLAMA, { ...BASE, globalBatch: 500 }), 'block')).toContain('batch-arithmetic');
    expect(rules(checkParallelLayout(LLAMA, { ...BASE, gradAccum: 32 }), 'block')).toContain('batch-arithmetic');
    expect(checkParallelLayout(LLAMA, { ...BASE, globalBatch: undefined, gradAccum: 64 }).resolved.globalBatch).toBe(512);
  });
  it('EP on a dense graph blocks; CP must divide the sequence', () => {
    expect(rules(checkParallelLayout(LLAMA, { ...BASE, ep: 2 }), 'block')).toContain('ep-experts');
    expect(rules(checkParallelLayout(LLAMA, { ...BASE, cp: 3, dp: 8 }), 'block')).toContain('cp-seq');
    expect(rules(checkParallelLayout(LLAMA, { ...BASE, cp: 2 }), 'block')).toEqual([]);
  });
  it('EP must divide the experts of a MoE graph', () => {
    const moe = fromConfig('test/moe', {
      model_type: 'qwen3_moe', architectures: ['Qwen3MoeForCausalLM'], vocab_size: 32000, hidden_size: 1024,
      intermediate_size: 2048, moe_intermediate_size: 256, num_hidden_layers: 8, num_attention_heads: 16,
      num_key_value_heads: 4, num_experts: 12, num_experts_per_tok: 2, max_position_embeddings: 4096, head_dim: 64,
    });
    expect(geometryOf(moe).numExperts).toBe(12);
    const ok: ParallelLayout = { tp: 1, pp: 2, dp: 4, ep: 4, microBatch: 1, globalBatch: 16, seqLen: 1024 };
    expect(rules(checkParallelLayout(moe, ok), 'block')).toEqual([]);
    expect(rules(checkParallelLayout(moe, { ...ok, ep: 8, dp: 8, globalBatch: 32 }), 'block')).toContain('ep-experts');
  });
  it('interleaved needs the blocks to split into pp x v chunks', () => {
    expect(rules(checkParallelLayout(LLAMA, { ...BASE, schedule: 'interleaved', virtualStages: 3 }), 'block')).toContain('interleaved-chunks');
    expect(rules(checkParallelLayout(LLAMA, { ...BASE, schedule: 'interleaved', virtualStages: 2 }), 'block')).toEqual([]);
  });
});

describe('2. stage balance on a 128k-vocab model at PP 4', () => {
  const r = checkParallelLayout(LLAMA, BASE);
  it('the last stage is the heaviest, because it carries the LM head and the loss', () => {
    expect(r.imbalance!.slowestStage).toBe(3);
    expect(r.stages[3].layers.extras).toEqual(['head+loss']);
    expect(r.stages[3].flopsPerToken).toBeGreaterThan(r.stages[1].flopsPerToken * 1.2);
    expect(r.imbalance!.estStepSlowdown).toBeGreaterThan(0.10);
    expect(rules(r, 'warn')).toContain('stage-imbalance');
  });
  it('the rebalance moves blocks off the last stage and predicts a faster step', () => {
    const reb = r.imbalance!.rebalanced!;
    expect(reb.layersPerStage.reduce((a, b) => a + b, 0)).toBe(32);
    expect(reb.layersPerStage[3]).toBeLessThan(8);
    expect(reb.estStepSpeedup).toBeGreaterThan(0.05);
    expect(reb.maxOverMean).toBeLessThan(r.imbalance!.maxOverMean);
    // Feeding the recommendation back in: no further rebalance to offer.
    const again = checkParallelLayout(LLAMA, { ...BASE, layersPerStage: reb.layersPerStage });
    expect(again.imbalance!.maxOverMean).toBeCloseTo(reb.maxOverMean, 6);
    expect(again.imbalance!.rebalanced).toBeNull();
  });
  it('counting the loss as its own layer is accepted as one more unit', () => {
    const r2 = checkParallelLayout(LLAMA, { ...BASE, headOnLast: false, layersPerStage: [9, 9, 8, 7] });
    expect(rules(r2, 'block')).toEqual([]);
    expect(r2.stages[3].layers).toMatchObject({ count: 6, extras: ['head+loss'] });
  });
  it('every finding says it is derived', () => {
    expect(r.basis).toMatch(/not measured/);
    expect(r.findings.find(f => f.rule === 'stage-imbalance')!.detail).toMatch(/not measured/);
  });
});

describe('optimal contiguous partition', () => {
  it('minimises the heaviest part, end weights included', () => {
    expect(optimalPartition([1, 1, 1, 1], 2, 0, 2)).toEqual([3, 1]);
    expect(optimalPartition([1, 1, 1, 1], 2)).toEqual([2, 2]);
    expect(optimalPartition([1, 1], 3)).toBeNull();
  });
  it('Megatron even split puts the remainder on the earliest stages', () => {
    expect(evenSplit(30, 4)).toEqual([8, 8, 7, 7]);
  });
});

describe('pipeline step time', () => {
  it('1F1B: (m-1) x slowest + sum of all stages', () => {
    expect(pipelineStepTime([100, 200], 8)).toBe(7 * 200 + 300);
    expect(pipelineStepTime([10, 10, 10, 10], 8)).toBe(7 * 10 + 40);
  });
  it('interleaved: the fill and drain shrink by v; equal stages give Megatron\'s m t + (p-1) t / v', () => {
    expect(pipelineStepTime([10, 10, 10, 10], 8, 2)).toBeCloseTo(8 * 10 + (3 * 10) / 2, 10);
    // and the bubble share matches bubbleFraction for equal stages
    const t = pipelineStepTime([10, 10, 10, 10], 8, 2);
    expect((t - 80) / t).toBeCloseTo(bubbleFraction(4, 8, 2), 10);
  });
  it('minimising the slowest stage minimises the step at every m and v (the sum is the same for every split)', () => {
    const rnd = (() => { let a = 12345; return () => { a = (a * 1103515245 + 12345) % 2147483648; return a / 2147483648; }; })();
    const splits = (n: number, k: number): number[][] => k === 1 ? [[n]] : Array.from({ length: n - k + 1 }, (_, i) => i + 1).flatMap(f => splits(n - f, k - 1).map(r => [f, ...r]));
    for (let trial = 0; trial < 40; trial++) {
      const n = 5 + Math.floor(rnd() * 5), k = 2 + Math.floor(rnd() * 3);
      const w = Array.from({ length: n }, () => 1 + rnd() * 3);
      const h0 = rnd() * 2, tk = rnd() * 6;
      const stagesOf = (sz: number[]) => { let s = 0; return sz.map((c, i) => { let x = 0; for (let j = s; j < s + c; j++) x += w[j]; s += c; return x + (i === 0 ? h0 : 0) + (i === sz.length - 1 ? tk : 0); }); };
      const best = optimalPartition(w, k, h0, tk)!;
      for (const m of [1, 2, 4, 8]) for (const v of [1, 2]) {
        const brute = Math.min(...splits(n, k).map(sz => pipelineStepTime(stagesOf(sz), m, v)));
        expect(pipelineStepTime(stagesOf(best), m, v)).toBeCloseTo(brute, 9);
      }
    }
  });
  it('the report gives the speedup at its own microbatch count, and keeps the asymptotic one as an extra field', () => {
    const r = checkParallelLayout(LLAMA, { ...BASE, globalBatch: 64 }); // 8 microbatches at PP 4
    const im = r.imbalance!;
    expect(im.costBasis).toBe('time');
    expect(im.step.microbatches).toBe(8);
    expect(im.estStepSlowdown).toBeLessThan(im.asymptoticSlowdown);
    expect(im.rebalanced!.estStepSpeedup).toBeLessThan(im.rebalanced!.asymptoticSpeedup);
    const ms = r.stages.map(s => s.estMsPerMicrobatch!);
    expect(im.step.currentMs).toBeCloseTo(pipelineStepTime(ms, 8), 6);
    // more microbatches move the reported number toward the asymptotic one
    const r2 = checkParallelLayout(LLAMA, { ...BASE, globalBatch: 1024 });
    expect(r2.imbalance!.estStepSlowdown).toBeGreaterThan(im.estStepSlowdown);
    expect(r2.imbalance!.estStepSlowdown).toBeLessThan(im.asymptoticSlowdown);
  });
  it('without a microbatch count it falls back to the asymptotic ratio and says so', () => {
    const r = checkParallelLayout(LLAMA, { ...BASE, globalBatch: undefined });
    expect(r.imbalance!.step.microbatches).toBeNull();
    expect(r.imbalance!.estStepSlowdown).toBe(r.imbalance!.asymptoticSlowdown);
    expect(r.imbalance!.step.formula).toMatch(/unknown/);
  });
  it('on an unknown card stage cost falls back to FLOPs', () => {
    const r = checkParallelLayout(LLAMA, { ...BASE, gpu: 'a100' });
    expect(r.imbalance!.costBasis).toBe('flops');
    expect(r.stages[0].estMsPerMicrobatch).toBeNull();
  });
});

describe('bandwidth-aware stage time', () => {
  const r = checkParallelLayout(LLAMA, BASE);
  it('each stage is matmul time plus memory-bound time', () => {
    for (const s of r.stages) expect(s.estMsPerMicrobatch).toBeCloseTo(s.msBreakdown!.matmul + s.msBreakdown!.memoryBound, 9);
    expect(r.stages[3].memBoundGbPerMicrobatch).toBeGreaterThan(r.stages[1].memBoundGbPerMicrobatch);
  });
  it('the same layout on a bandwidth-poor card has a heavier memory-bound share', () => {
    const l4 = checkParallelLayout(LLAMA, { ...BASE, gpu: 'l4' }).stages[3];
    const h = r.stages[3];
    expect(l4.msBreakdown!.memoryBound / l4.estMsPerMicrobatch!).toBeGreaterThan(h.msBreakdown!.memoryBound / h.estMsPerMicrobatch!);
  });
});

describe('the fp32 logits on the stage with the loss', () => {
  it('adds seq x vocab x 4 bytes x 2 to the last stage peak, divided by TP, and nothing elsewhere', () => {
    const r = checkParallelLayout(LLAMA, BASE);
    expect(r.stages[3].lossLogitsGb).toBeCloseTo((2 * 4096 * 128256 * 4) / 4 / 1e9, 6);
    expect(r.stages.slice(0, 3).every(s => s.lossLogitsGb === 0)).toBe(true);
  });
  it('a fused or chunked loss drops it and moves fewer bytes', () => {
    const plain = checkParallelLayout(LLAMA, BASE).stages[3];
    const fused = checkParallelLayout(LLAMA, { ...BASE, fusedCrossEntropy: true }).stages[3];
    expect(fused.lossLogitsGb).toBe(0);
    expect(plain.peakGbPerGpu - fused.peakGbPerGpu).toBeCloseTo(plain.lossLogitsGb, 6);
    expect(fused.estMsPerMicrobatch!).toBeLessThan(plain.estMsPerMicrobatch!);
    expect(readLayout({ micro_batch: 1, seq_len: 8, fused_cross_entropy: true })).toMatchObject({ fusedCrossEntropy: true });
  });
});

describe('3. pipeline bubble', () => {
  it('(p-1)/(m+p-1) for 1F1B, divided by v for interleaved', () => {
    expect(bubbleFraction(4, 8)).toBeCloseTo(3 / 11, 10);
    expect(bubbleFraction(4, 8, 2)).toBeCloseTo(1.5 / 9.5, 10);
    expect(bubbleFraction(1, 8)).toBe(0);
  });
  it('the microbatch count it recommends is the smallest that clears the target', () => {
    const m = microbatchesForBubble(8, 0.15);
    expect(bubbleFraction(8, m)).toBeLessThanOrEqual(0.15);
    expect(bubbleFraction(8, m - 1)).toBeGreaterThan(0.15);
  });
  it('warns with the count that fixes it', () => {
    const r = checkParallelLayout(LLAMA, { ...BASE, globalBatch: 64 }); // 8 microbatches at PP 4
    expect(r.bubble!.fraction).toBeCloseTo(3 / 11, 10);
    const f = r.findings.find(x => x.rule === 'pipeline-bubble')!;
    expect(f.severity).toBe('warn');
    expect(f.fix).toContain(String(microbatchesForBubble(4, 0.15)));
  });
});

describe('4. per-stage memory', () => {
  it('fits at TP 4 x PP 4 on H100, and the first stage holds the most in-flight microbatches', () => {
    const r = checkParallelLayout(LLAMA, BASE);
    expect(r.stages.every(s => s.fitsGpu === 'fits')).toBe(true);
    expect(r.stages.map(s => s.inFlightMicrobatches)).toEqual([4, 3, 2, 1]);
    expect(r.stages[3].peakGbUpperPerGpu).toBeGreaterThan(r.stages[3].peakGbPerGpu);
  });
  it('blocks when a stage does not fit the card', () => {
    const r = checkParallelLayout(LLAMA, { tp: 1, pp: 2, dp: 1, microBatch: 1, gradAccum: 8, seqLen: 4096, gpu: 'l4' });
    expect(rules(r, 'block')).toContain('stage-memory');
    expect(r.stages.some(s => s.fitsGpu === 'does_not_fit')).toBe(true);
  });
  it('ZeRO shards the optimizer state, and stage 3 shards the weights too', () => {
    const z0 = checkParallelLayout(LLAMA, BASE).stages[1].stateGbPerGpu;
    const z1 = checkParallelLayout(LLAMA, { ...BASE, zeroStage: 1 }).stages[1].stateGbPerGpu;
    const z3 = checkParallelLayout(LLAMA, { ...BASE, fsdp: true }).stages[1].stateGbPerGpu;
    expect(z1).toBeLessThan(z0);
    expect(z3).toBeLessThan(z1);
    expect(z0 / z1).toBeCloseTo(16 / (8 + 8 / 8), 6);
  });
  it('activation checkpointing cuts the stored activations and costs a recompute', () => {
    const plain = checkParallelLayout(LLAMA, BASE).stages[1];
    const ac = checkParallelLayout(LLAMA, { ...BASE, activationCheckpointing: true }).stages[1];
    expect(ac.activationGbPerMicrobatch).toBeLessThan(plain.activationGbPerMicrobatch / 2);
    expect(ac.flopsPerToken).toBeCloseTo(plain.flopsPerToken * 4 / 3, 0);
  });
  it('skips with a reason on an unknown card', () => {
    const r = checkParallelLayout(LLAMA, { ...BASE, gpu: 'a100' }); // ambiguous: 40 GB or 80 GB
    expect(r.skipped.map(s => s.check)).toContain('stage-memory');
    expect(resolveLayoutGpu('h100')!.id).toBe('h100-sxm');
    expect(resolveLayoutGpu('a100')).toBeNull();
  });
});

describe('5. sequence-length imbalance across DP ranks', () => {
  const spread = (d: number) => [{ len: 2048 - d, count: 1 }, { len: 2048 + d, count: 1 }];
  it('grows with the variance of the lengths at a fixed mean', () => {
    const r = [0, 512, 1024, 1920].map(d => seqImbalance(d === 0 ? [{ len: 2048, count: 1 }] : spread(d), 16, 8, 1e9, 1e5).expectedMaxOverMean);
    expect(r[0]).toBeCloseTo(1, 10);
    for (let i = 1; i < r.length; i++) expect(r[i]).toBeGreaterThan(r[i - 1]);
  });
  it('packing to a token budget removes most of it', () => {
    const r = seqImbalance(spread(1920), 16, 8, 1e9, 1e5);
    expect(r.packedEstimate).toBeLessThan(r.expectedMaxOverMean);
    expect(r.packedEstimate).toBeGreaterThanOrEqual(1);
  });
  it('is deterministic, and falls back to a normal approximation at scale', () => {
    expect(seqImbalance(spread(1000), 8, 4, 1, 1)).toEqual(seqImbalance(spread(1000), 8, 4, 1, 1));
    const big = seqImbalance(spread(1000), 1024, 256, 1, 1e-3);
    expect(big.method).toBe('normal-approximation');
    expect(big.expectedMaxOverMean).toBeGreaterThan(1);
  });
  it('runs only with a histogram, and warns with packing as the fix', () => {
    expect(checkParallelLayout(LLAMA, BASE).skipped.map(s => s.check)).toContain('dp-seq-imbalance');
    const r = checkParallelLayout(LLAMA, { ...BASE, globalBatch: 64, seqLenHistogram: [{ len: 256, count: 70 }, { len: 4096, count: 30 }] });
    expect(r.dpSeqImbalance!.estSlowdown).toBeGreaterThan(0.05);
    expect(r.findings.find(f => f.rule === 'dp-seq-imbalance')!.fix).toMatch(/Pack/);
  });
});

describe('reading a layout from a body or flags', () => {
  it('snake_case, camelCase and strings', () => {
    expect(readLayout({ tp: '4', pp: 2, dp: 1, micro_batch: 1, seq_len: '2048', layers_per_stage: '15,17', schedule: 'Interleaved', zero_stage: 1 }))
      .toMatchObject({ tp: 4, pp: 2, dp: 1, microBatch: 1, seqLen: 2048, layersPerStage: [15, 17], schedule: 'interleaved', zeroStage: 1 });
  });
  it('refuses what it cannot read, naming the field', () => {
    expect(readLayout({ tp: 0, micro_batch: 1, seq_len: 8 })).toEqual({ error: '`layout.tp` must be a positive integer.' });
    expect(readLayout({ tp: 1 })).toEqual({ error: '`layout.micro_batch` is required.' });
    expect(readLayout({ micro_batch: 1, seq_len: 8, schedule: 'gpipe' })).toHaveProperty('error');
    expect(readLayout([])).toHaveProperty('error');
  });
  it('a histogram from CSV text or rows', () => {
    expect(readHistogram('len,count\n512,10\n2048,5\n')).toEqual({ histogram: [{ len: 512, count: 10 }, { len: 2048, count: 5 }] });
    expect(readHistogram([[512, 3]])).toEqual({ histogram: [{ len: 512, count: 3 }] });
    expect(readHistogram('512,x')).toHaveProperty('error');
  });
  it('renders a table with every stage and the basis sentence', () => {
    const text = renderLayoutText(checkParallelLayout(LLAMA, BASE), 'llama');
    expect(text).toMatch(/head\+loss/);
    expect(text).toMatch(/Rebalanced split/);
    expect(text).toContain('Nothing here was timed');
    expect(text).toMatch(/predicted [\d.]+% faster per step at 64 microbatches/);
    expect(text).not.toMatch(/about [\d.]+% faster/);
    expect(text).not.toMatch(/[\u2013\u2014]/);
  });
});

describe('tied LM head (tie_word_embeddings)', () => {
  // Qwen3-0.6B geometry: the converter emits no LM head node when the head is tied.
  const QWEN_TIED = fromConfig('test/qwen3-0.6b-like', {
    model_type: 'qwen3', architectures: ['Qwen3ForCausalLM'],
    vocab_size: 151936, hidden_size: 1024, intermediate_size: 3072, num_hidden_layers: 28,
    num_attention_heads: 16, num_key_value_heads: 8, head_dim: 128, max_position_embeddings: 40960,
    rms_norm_eps: 1e-6, rope_theta: 1000000, tie_word_embeddings: true, hidden_act: 'silu',
  });
  const r = checkParallelLayout(QWEN_TIED, { tp: 1, pp: 2, dp: 1, microBatch: 1, globalBatch: 8, seqLen: 2048, gpu: 'l4' });
  it('still costs the head matmul and the loss on the last stage, and says so', () => {
    expect(r.stages[1].flopsPerToken).toBeGreaterThan(r.stages[0].flopsPerToken * 1.3);
    expect(r.imbalance!.slowestStage).toBe(1);
    expect(rules(r, 'info')).toContain('tied-head');
  });
  it('the last stage holds its own copy of the tied matrix', () => {
    expect(r.stages[1].params).toBeGreaterThanOrEqual(151936 * 1024);
  });
});
