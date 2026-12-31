import { describe, it, expect } from 'vitest';
import { estimateModelCost, kvBytesPerTokenForModel, GPU_SPECS, DEFAULT_COST_INPUTS, type ModelCostInputs } from './costEstimator';
import type { ModelArchitecture, MLComponent } from '@/types';

const attn = (type: string, params: Record<string, unknown>): ModelArchitecture => ({
  id: 'a', name: 'A',
  components: [
    { id: 'in', type: 'input', name: 'in', position: { x: 0, y: 0 }, params: {}, inputs: [], outputs: [] } as any,
    { id: 'x', type, name: 'attn', position: { x: 0, y: 0 }, params, inputShape: [512], outputShape: [512], inputs: [], outputs: [] } as any,
  ],
  connections: [], groups: [],
});

const lin = (id: string, inF: number, outF: number): MLComponent =>
  ({ id, type: 'linear', name: id, position: { x: 0, y: 0 },
     params: { inFeatures: inF, outFeatures: outF },
     inputShape: [inF], outputShape: [outF], inputs: [], outputs: [] });

const model: ModelArchitecture = {
  id: 'm', name: 'M',
  components: [lin('fc1', 1024, 1024), lin('fc2', 1024, 1024)],
  connections: [{ id: 'c', from: 'fc1', to: 'fc2', fromPort: 'bottom', toPort: 'top' }],
  groups: [],
};

const inputs = (over: Partial<ModelCostInputs> = {}): ModelCostInputs =>
  ({ ...DEFAULT_COST_INPUTS, ...over });

describe('estimateModelCost', () => {
  it('produces a complete report with one prediction per known GPU', () => {
    const r = estimateModelCost(model, inputs());
    expect(r.totals.paramCount).toBeGreaterThan(0);
    expect(r.layers).toHaveLength(2);
    expect(r.perGpu).toHaveLength(GPU_SPECS.length);
    expect(r.trainingMemory.totalBytes).toBeGreaterThan(0);
    expect(r.inferenceMemory.totalBytes).toBeGreaterThan(0);
  });

  it('higher precision means more weight bytes (fp32 = 2x bf16)', () => {
    const fp32 = estimateModelCost(model, inputs({ precision: 'fp32' }));
    const bf16 = estimateModelCost(model, inputs({ precision: 'bf16' }));
    expect(fp32.totals.paramBytes).toBe(bf16.totals.paramBytes * 2);
  });

  it('SGD carries no optimizer state; AdamW carries the most', () => {
    const sgd = estimateModelCost(model, inputs({ optimizer: 'sgd' }));
    const adamw = estimateModelCost(model, inputs({ optimizer: 'adamw' }));
    expect(sgd.trainingMemory.optimizerBytes).toBe(0);
    expect(adamw.trainingMemory.optimizerBytes).toBeGreaterThan(sgd.trainingMemory.optimizerBytes);
  });

  it('LoRA drastically shrinks the trainable parameter count', () => {
    const full = estimateModelCost(model, inputs({ peft: 'none' }));
    const lora = estimateModelCost(model, inputs({ peft: 'lora', loraRank: 8 }));
    expect(lora.totals.trainableParamCount).toBeLessThan(full.totals.trainableParamCount);
    // full fine-tune trains every parameter
    expect(full.totals.trainableParamCount).toBe(full.totals.paramCount);
  });

  it('gradient checkpointing reduces training memory', () => {
    const off = estimateModelCost(model, inputs({ gradientCheckpointing: false }));
    const on  = estimateModelCost(model, inputs({ gradientCheckpointing: true }));
    expect(on.trainingMemory.totalBytes).toBeLessThan(off.trainingMemory.totalBytes);
  });

  it('layers are sorted by FLOPs descending in the breakdown', () => {
    const r = estimateModelCost(model, inputs());
    for (let i = 1; i < r.layers.length; i++) {
      expect(r.layers[i - 1].flopsMAC).toBeGreaterThanOrEqual(r.layers[i].flopsMAC);
    }
  });

  it('is deterministic', () => {
    expect(estimateModelCost(model, inputs())).toEqual(estimateModelCost(model, inputs()));
  });
});

describe('KV cache: GQA/MQA head sharing', () => {
  it('GQA 8:2 caches 1/4 of full MHA at the same dim', () => {
    const mha = attn('multiHeadAttention', { embedDim: 512, numHeads: 8 });
    const gqa = attn('groupedQueryAttention', { embedDim: 512, numHeads: 8, numKVHeads: 2 });
    expect(kvBytesPerTokenForModel(gqa)).toBeCloseTo(kvBytesPerTokenForModel(mha) / 4, 5);
  });

  it('honours a decoupled headDim (Gemma-style)', () => {
    const coupled   = attn('groupedQueryAttention', { embedDim: 512, numHeads: 8, numKVHeads: 2 });
    const decoupled = attn('groupedQueryAttention', { embedDim: 512, numHeads: 8, numKVHeads: 2, headDim: 256 });
    // headDim 256 vs default 64 (=512/8) → 4× the KV cache.
    expect(kvBytesPerTokenForModel(decoupled)).toBeCloseTo(kvBytesPerTokenForModel(coupled) * 4, 5);
  });
});

describe('attention-score scratch (FlashAttention)', () => {
  const long = inputs({ seqLen: 2048, batchSize: 1, precision: 'bf16' });

  it('non-Flash MHA materialises O(seq²) scores; Flash zeroes them', () => {
    const plain = estimateModelCost(attn('multiHeadAttention', { embedDim: 512, numHeads: 8 }), long);
    const flash = estimateModelCost(attn('multiHeadAttention', { embedDim: 512, numHeads: 8, flashAttention: true }), long);
    expect(plain.totals.attentionScratchBytes).toBe(8 * 2048 * 2048 * 2); // heads × seq² × bytes
    expect(flash.totals.attentionScratchBytes).toBe(0);
    expect(flash.inferenceMemory.totalBytes).toBeLessThan(plain.inferenceMemory.totalBytes);
  });

  it('sliding window bounds the scratch at the window', () => {
    const win = estimateModelCost(attn('localAttention', { embedDim: 512, numHeads: 8, windowSize: 256 }), long);
    expect(win.totals.attentionScratchBytes).toBe(8 * 2048 * 256 * 2); // heads × seq × window × bytes
  });

  it('is negligible at seqLen=1, so non-LM costs are unchanged', () => {
    const r = estimateModelCost(attn('multiHeadAttention', { embedDim: 512, numHeads: 8 }), inputs());
    expect(r.totals.attentionScratchBytes).toBe(8 * 1 * 1 * 2);
  });
});
