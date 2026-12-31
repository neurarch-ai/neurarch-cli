import { describe, it, expect } from 'vitest';
import { nonGemmOf, ropeOf, nonGemmMs, NONGEMM_RATES, KERNEL_GAP_US, NONGEMM_BW_EFFICIENCY } from './nonGemmCost';
import { readLayout } from './parallelLayout';
import type { MLComponent } from '../types';

const comp = (type: string, params: Record<string, unknown> = {}) => ({ id: type, type, name: type, params } as unknown as MLComponent);

describe('nonGemmCost', () => {
  it('prices bytes at 90% of the datasheet bandwidth plus 0.9 us per kernel', () => {
    expect(NONGEMM_BW_EFFICIENCY).toBe(0.9);
    expect(KERNEL_GAP_US).toBe(0.9);
    expect(nonGemmMs(2.7e9, 0, 3000)).toBeCloseTo(1, 6);
    expect(nonGemmMs(0, 1000, 3000)).toBeCloseTo(0.9, 6);
  });
  it('the eager RMSNorm moves 10x the bytes of a fused one and launches more kernels', () => {
    const e = nonGemmOf(comp('rmsNorm'), [4096, 1024], 'eager', false);
    const f = nonGemmOf(comp('rmsNorm'), [4096, 1024], 'fused', false);
    expect(e.bytes / f.bytes).toBe(10);
    expect(e.kernels).toBeGreaterThan(f.kernels);
  });
  it('prices Qwen3 q / k norms on the attention only when told, and GQA backward only when kv < heads', () => {
    const attn = comp('groupedQueryAttention', { embedDim: 1024, numHeads: 16, numKVHeads: 8, headDim: 128 });
    const a = nonGemmOf(attn, [4096, 1024], 'eager', false), b = nonGemmOf(attn, [4096, 1024], 'eager', true);
    expect(b.bytes - a.bytes).toBe(NONGEMM_RATES.eager.qkNorm.bytes * 4096 * 24 * 128);
    const mha = nonGemmOf(comp('groupedQueryAttention', { embedDim: 1024, numHeads: 16, numKVHeads: 16, headDim: 64 }), [4096, 1024], 'fused', false);
    expect(mha.bytes).toBe(0);
  });
  it('RoPE: eager rotate_half moves 52 bytes per q / k element, fused 8', () => {
    const attn = comp('groupedQueryAttention', { embedDim: 1024, numHeads: 16, numKVHeads: 8, headDim: 128 });
    expect(ropeOf(attn, [10, 1024], 'eager').bytes).toBe(52 * 10 * 24 * 128);
    expect(ropeOf(attn, [10, 1024], 'fused').bytes).toBe(8 * 10 * 24 * 128);
  });
  it('dropout costs nothing at p = 0', () => {
    expect(nonGemmOf(comp('dropout', { p: 0 }), [10, 10], 'eager', false).bytes).toBe(0);
    expect(nonGemmOf(comp('dropout', { p: 0.1 }), [10, 10], 'eager', false).bytes).toBe(1000);
  });
  it('readLayout takes kernel_stack and qk_norm, and refuses an unknown stack', () => {
    const r = readLayout({ micro_batch: 1, seq_len: 2048, kernel_stack: 'fused', qk_norm: true });
    expect(r).toMatchObject({ kernelStack: 'fused', qkNorm: true });
    expect(readLayout({ micro_batch: 1, seq_len: 2048, kernel_stack: 'compiled' })).toHaveProperty('error');
  });
});
