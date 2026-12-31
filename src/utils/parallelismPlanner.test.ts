/**
 * Tests for the ch.5-style parallelism decision procedure. The interesting
 * properties are the regime boundaries, not exact numbers: small model → DP,
 * big model → FSDP, starved batch → TP joins, MoE inflates the floor.
 */
import { describe, expect, it } from 'vitest';
import { gpuById } from './hardwareSpecs';
import { planParallelism } from './parallelismPlanner';

const h100 = gpuById('h100-sxm')!;

describe('planParallelism', () => {
  it('small model + big batch → plain DP, no sharding', () => {
    const plan = planParallelism({
      gpu: h100, numGpus: 8, batchTokens: 512 * 1024,
      paramCount: 100e6, ffDim: 3072,
    });
    expect(plan.tp).toBe(1);
    expect(plan.dp).toBe(8);
    expect(plan.usesFsdp).toBe(false);
    expect(plan.commBound).toBe(false);
    expect(plan.expectedMFU).toBeCloseTo(0.4, 5);
    // Replicated: every GPU holds the full state.
    expect(plan.perGpuStateBytes).toBeCloseTo(100e6 * 18, -3);
  });

  it('70B-class model → FSDP shards the state across all GPUs', () => {
    const plan = planParallelism({
      gpu: h100, numGpus: 64, batchTokens: 2e6,
      paramCount: 70e9, ffDim: 28672,
    });
    expect(plan.fitsSingleGpu).toBe(false);
    expect(plan.usesFsdp).toBe(true);
    expect(plan.perGpuStateBytes).toBeCloseTo((70e9 * 18) / 64, -3);
    // 2M tokens / 64 GPUs ≈ 31k per GPU, way above the ~2.2k floor.
    expect(plan.commBound).toBe(false);
  });

  it('starved batch pulls in tensor parallelism and the mixed floor', () => {
    // 16 GPUs but only 8k tokens per step: pure DP gives 512/GPU < ~2.2k floor.
    const plan = planParallelism({
      gpu: h100, numGpus: 16, batchTokens: 8192,
      paramCount: 13e9, ffDim: 13824,
    });
    expect(plan.tp).toBeGreaterThan(1);
    expect(plan.tp).toBeLessThanOrEqual(plan.tpMaxWays);
    // Mixed FSDP+TP floor is far below the pure-DP floor.
    expect(plan.minTokensPerGpu).toBeLessThan(2200);
    expect(plan.commBound).toBe(false);
  });

  it('hopeless batch is flagged comm-bound with degraded MFU', () => {
    const plan = planParallelism({
      gpu: h100, numGpus: 64, batchTokens: 512,
      paramCount: 70e9, ffDim: 28672,
    });
    expect(plan.commBound).toBe(true);
    expect(plan.expectedMFU).toBeLessThan(0.4);
    expect(plan.notes.join(' ')).toMatch(/communication-bound/i);
  });

  it('MoE inflation raises the DP floor by E/k', () => {
    const dense = planParallelism({ gpu: h100, numGpus: 8, batchTokens: 1e6, paramCount: 1e9, ffDim: 4096 });
    const moe = planParallelism({ gpu: h100, numGpus: 8, batchTokens: 1e6, paramCount: 1e9, ffDim: 4096, moeInflation: 32 });
    expect(moe.minTokensPerGpu).toBeGreaterThanOrEqual(dense.minTokensPerGpu * 31);
  });

  it('TP ceiling follows the link: PCIe-only GPUs cap TP hard', () => {
    const t4 = gpuById('t4')!; // no NVLink → 32 GB/s fallback
    const plan = planParallelism({ gpu: t4, numGpus: 8, batchTokens: 1024, paramCount: 3e9, ffDim: 11008 });
    // C/W on PCIe is enormous; ffDim/cw collapses toward 1-5 ways.
    expect(plan.tpMaxWays).toBeLessThanOrEqual(5);
  });
});
