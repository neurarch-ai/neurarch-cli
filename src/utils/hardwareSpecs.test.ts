/**
 * Tests for the shared hardware-spec table + roofline helpers. The point of
 * this file is to pin the PHYSICS so the per-panel estimators can't drift
 * apart again (they used to carry four inconsistent GPU tables).
 */
import { describe, expect, it } from 'vitest';
import {
  GPU_HARDWARE,
  gpuById,
  MODAL_SKU_TO_GPU_ID,
  machineBalance,
  criticalBatchSize,
  rooflineTime,
  kvCachePerTokenBytes,
  decodeStepEstimate,
  prefillSeconds,
} from './hardwareSpecs';

const h100 = gpuById('h100-sxm')!;
const a10g = gpuById('a10g')!;

describe('GPU_HARDWARE table', () => {
  it('has unique ids and positive physics on every row', () => {
    const ids = new Set(GPU_HARDWARE.map(g => g.id));
    expect(ids.size).toBe(GPU_HARDWARE.length);
    for (const g of GPU_HARDWARE) {
      expect(g.memoryGB).toBeGreaterThan(0);
      expect(g.bf16TFLOPS).toBeGreaterThan(0);
      expect(g.fp32TFLOPS).toBeGreaterThan(0);
      expect(g.memBandwidthGBs).toBeGreaterThan(0);
    }
  });

  it('uses dense (sparsity-off) numbers: H100 is 989, not the 1979 sparsity figure', () => {
    expect(h100.bf16TFLOPS).toBe(989);
  });

  it('every Modal SKU maps to a real hardware row', () => {
    for (const [sku, id] of Object.entries(MODAL_SKU_TO_GPU_ID)) {
      expect(gpuById(id), `${sku} → ${id}`).toBeTruthy();
    }
  });

  it('carries the scaling-book TPU generations with sane rooflines', () => {
    const v5e = gpuById('tpu-v5e')!;
    expect(v5e.tier).toBe('tpu');
    // v5e machine balance ≈ 240 FLOPs/byte, the book's B_crit anchor.
    expect(machineBalance(v5e)).toBeGreaterThan(220);
    expect(machineBalance(v5e)).toBeLessThan(260);
    expect(gpuById('tpu-v5p')!.memoryGB).toBe(96);
    expect(gpuById('tpu-v6e')!.bf16TFLOPS).toBeGreaterThan(gpuById('tpu-v5p')!.bf16TFLOPS);
  });
});

describe('roofline', () => {
  it('H100 machine balance ≈ 295 FLOPs/byte at bf16 (the scaling-book number)', () => {
    expect(machineBalance(h100)).toBeGreaterThan(270);
    expect(machineBalance(h100)).toBeLessThan(320);
  });

  it('critical batch size ≈ machine balance at bf16, halves at int8 weights', () => {
    expect(criticalBatchSize(h100, 2)).toBe(Math.round(machineBalance(h100)));
    expect(criticalBatchSize(h100, 1)).toBe(Math.round(machineBalance(h100) / 2));
  });

  it('classifies low-intensity ops as memory-bound and high-intensity as compute-bound', () => {
    // 1 FLOP per byte — far below any machine balance.
    const mem = rooflineTime(1e9, 1e9, h100);
    expect(mem.boundBy).toBe('memory');
    expect(mem.seconds).toBe(mem.memorySeconds);
    // 10k FLOPs per byte — far above.
    const comp = rooflineTime(1e13, 1e9, h100);
    expect(comp.boundBy).toBe('compute');
    expect(comp.seconds).toBe(comp.computeSeconds);
  });

  it('the same op can flip bound-ness across GPUs (A10G is bandwidth-starved vs H100)', () => {
    // ~200 FLOPs/byte: above A10G's balance (~117), below H100's (~295).
    const flops = 200e9, bytes = 1e9;
    expect(rooflineTime(flops, bytes, a10g).boundBy).toBe('compute');
    expect(rooflineTime(flops, bytes, h100).boundBy).toBe('memory');
  });
});

describe('kvCachePerTokenBytes', () => {
  it('GQA shrinks the cache by the KV/query head ratio', () => {
    const mha = kvCachePerTokenBytes({ numLayers: 32, kvHeads: 32, headDim: 128, bytesPerValue: 2 });
    const gqa = kvCachePerTokenBytes({ numLayers: 32, kvHeads: 8, headDim: 128, bytesPerValue: 2 });
    expect(gqa).toBe(mha / 4);
  });

  it('LLaMA-3-8B-shaped cache matches the hand calculation', () => {
    // 2 × 8 kvHeads × 128 headDim × 2 bytes × 32 layers = 131072 B/token
    expect(kvCachePerTokenBytes({ numLayers: 32, kvHeads: 8, headDim: 128, bytesPerValue: 2 }))
      .toBe(131072);
  });

  it('MLA caches one latent (+ RoPE slice), not 2×heads×headDim', () => {
    // DeepSeek-shaped: latent 512 + rope 64 vs GQA-8 at headDim 128
    const mla = kvCachePerTokenBytes({ numLayers: 60, bytesPerValue: 2, mlaLatentDim: 512, mlaRopeDim: 64 });
    const gqa = kvCachePerTokenBytes({ numLayers: 60, bytesPerValue: 2, kvHeads: 8, headDim: 128 });
    expect(mla).toBe((512 + 64) * 2 * 60);
    expect(mla).toBeLessThan(gqa / 3); // order-of-magnitude-ish saving
  });
});

describe('decodeStepEstimate', () => {
  // An 8B-param model served in bf16.
  const weightBytes = 8e9 * 2;
  const flopsPerToken = 2 * 8e9;
  const kvBytesPerRequest = 131072 * 8192; // LLaMA-3-8B at 8k context

  it('decode at small batch is memory-bound; throughput rises with batch', () => {
    const b1 = decodeStepEstimate({ gpu: h100, batchSize: 1, weightBytes, kvBytesPerRequest, flopsPerToken });
    const b32 = decodeStepEstimate({ gpu: h100, batchSize: 32, weightBytes, kvBytesPerRequest, flopsPerToken });
    expect(b1.boundBy).toBe('memory');
    expect(b32.tokensPerSecond).toBeGreaterThan(b1.tokensPerSecond * 4);
    // ...but each individual request gets slower as the batch grows.
    expect(b32.perRequestTokensPerSecond).toBeLessThan(b1.perRequestTokensPerSecond);
  });

  it('B=1 decode speed is bandwidth ÷ (weights + KV), nowhere near the TFLOPS number', () => {
    const b1 = decodeStepEstimate({ gpu: h100, batchSize: 1, weightBytes, kvBytesPerRequest, flopsPerToken, memoryUtilization: 1 });
    const expected = 1 / ((weightBytes + kvBytesPerRequest) / (h100.memBandwidthGBs * 1e9));
    expect(b1.perRequestTokensPerSecond).toBeCloseTo(expected, 5);
    // A pure-compute estimate would claim ~37k tok/s; reality is ~200.
    expect(b1.perRequestTokensPerSecond).toBeLessThan(500);
  });

  it('past the critical batch the MLP side flips to compute-bound', () => {
    const crit = criticalBatchSize(h100);
    const big = decodeStepEstimate({
      gpu: h100, batchSize: crit * 4, weightBytes, kvBytesPerRequest: 0, flopsPerToken,
      computeUtilization: 1, memoryUtilization: 1,
    });
    expect(big.boundBy).toBe('compute');
  });
});

describe('prefillSeconds', () => {
  it('scales linearly with prompt length', () => {
    const one = prefillSeconds(1000, 2 * 8e9, h100);
    const two = prefillSeconds(2000, 2 * 8e9, h100);
    expect(two).toBeCloseTo(one * 2, 10);
  });
});
