import { describe, expect, it } from 'vitest';
import { gpuById } from './hardwareSpecs';
import { planServing } from './servingPlanner';

const h100 = gpuById('h100-sxm')!;

// An 8B dense model served fp16 with a LLaMA-3-ish KV cache.
const BASE = {
  gpu: h100,
  weightBytes: 8e9 * 2,
  kvBytesPerToken: 131072, // 32L × 8kv × 128hd × 2B × 2(K+V)... canonical
  flopsPerToken: 2 * 8e9,
};

describe('planServing', () => {
  it('longer prompts shift capacity toward prefill (ratio grows with prompt length)', () => {
    const long = planServing({ ...BASE, promptTokens: 8192, genTokens: 512, batchSize: 32 });
    const short = planServing({ ...BASE, promptTokens: 512, genTokens: 512, batchSize: 32 });
    // The absolute ratio depends on the chip's compute-to-bandwidth balance
    // (the book's 3:1 example is a TPU v5e); the monotone shape is universal.
    expect(long.prefillToDecodeRatio).toBeGreaterThan(short.prefillToDecodeRatio * 4);
  });

  it('short prompts flip the ratio below 1', () => {
    const plan = planServing({ ...BASE, promptTokens: 128, genTokens: 1024, batchSize: 8 });
    expect(plan.prefillToDecodeRatio).toBeLessThan(1);
  });

  it('bigger decode batches drive cost per million tokens down', () => {
    const at = (batchSize: number) =>
      planServing({ ...BASE, promptTokens: 2048, genTokens: 512, batchSize, hourlyUsd: 8.3 }).costPerMTokens!;
    expect(at(64)).toBeLessThan(at(4));
  });

  it('fleet sizing covers the target QPS on both sides', () => {
    const plan = planServing({ ...BASE, promptTokens: 4096, genTokens: 512, batchSize: 32, targetQps: 10 });
    expect(plan.fleet).toBeDefined();
    expect(plan.fleet!.decodeGpus * plan.decodeQpsPerReplica).toBeGreaterThanOrEqual(10);
    expect(plan.fleet!.prefillGpus * plan.prefillQpsPerGpu).toBeGreaterThanOrEqual(10);
    expect(plan.fleet!.totalGpus).toBe(plan.fleet!.prefillGpus + plan.fleet!.decodeGpus);
  });

  it('flags when the batch KV no longer fits the replica', () => {
    const plan = planServing({ ...BASE, promptTokens: 100_000, genTokens: 512, batchSize: 64 });
    expect(plan.fits).toBe(false);
  });
});
