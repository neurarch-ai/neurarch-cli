/** @vitest-environment node */
import { describe, expect, it } from 'vitest';
import { changeSpecId, describeChangeSpec, readChangeSpec, resolveGpu } from './changeSpec';

describe('readChangeSpec', () => {
  it('reads a full spec and fills the defaults it documents', () => {
    const r = readChangeSpec({
      base: 'hf:Qwen/Qwen3-0.6B',
      adapter: { peft: 'LoRA', rank: '16', targets: ['q_proj', 'v_proj'] },
      quant: 'int8',
      serving: { gpu: 'a100-40g', promptTokens: 4096 },
      constraints: { must_fit: 'A100-40GB', max_cost_usd: '12', allow_gpu: true },
    });
    expect(r).not.toBeNull();
    expect(r!.problems).toEqual([]);
    expect(r!.spec).toEqual({
      base: 'hf:Qwen/Qwen3-0.6B',
      adapter: { peft: 'lora', rank: 16, targets: ['q_proj', 'v_proj'] },
      quant: { precision: 'int8' },
      serving: { gpu: 'a100-40g', promptTokens: 4096, genTokens: 256, batchSize: 8 },
      constraints: { must_fit: 'A100-40GB', max_cost_usd: 12, allow_gpu: true },
    });
  });

  it('reports what it cannot read instead of throwing or guessing', () => {
    const r = readChangeSpec({ adapter: { peft: 'prefix', rank: 8 }, quant: 'bf16', serving: { gpu: 7 }, constraints: { max_memory_gb: 'lots' } });
    expect(r!.spec.adapter).toBeNull();
    expect(r!.spec.quant).toBeNull();
    expect(r!.spec.serving).toBeNull();
    expect(r!.spec.constraints).toEqual({});
    expect(r!.problems.length).toBe(4);
    expect(r!.problems.join(' ')).toMatch(/adapter\.peft/);
    expect(r!.problems.join(' ')).toMatch(/quant\.precision/);
  });

  it('is null for anything that is not an object', () => {
    expect(readChangeSpec('lora')).toBeNull();
    expect(readChangeSpec(null)).toBeNull();
    expect(readChangeSpec([1])).toBeNull();
  });

  it('an empty object is an empty spec, not a problem', () => {
    const r = readChangeSpec({});
    expect(r!.problems).toEqual([]);
    expect(r!.spec).toEqual({ base: null, adapter: null, quant: null, serving: null, constraints: {} });
  });
});

describe('changeSpecId', () => {
  const a = readChangeSpec({ adapter: { peft: 'lora', rank: 16, targets: ['q_proj'] }, quant: 'int8', constraints: { must_fit: 'T4' } })!.spec;
  const b = readChangeSpec({ constraints: { must_fit: 'T4' }, quant: { precision: 'int8' }, adapter: { targets: ['q_proj'], rank: 16, peft: 'lora' } })!.spec;

  it('does not depend on key order or spelling of the same intent', () => {
    expect(changeSpecId(a, 'abcd1234')).toBe(changeSpecId(b, 'abcd1234'));
    expect(changeSpecId(a, 'abcd1234')).toMatch(/^[0-9a-f]{8}$/);
  });

  it('changes with the base fingerprint and with any field', () => {
    expect(changeSpecId(a, 'abcd1234')).not.toBe(changeSpecId(a, 'abcd1235'));
    const c = { ...a, adapter: { ...a.adapter!, rank: 32 } };
    expect(changeSpecId(c, 'abcd1234')).not.toBe(changeSpecId(a, 'abcd1234'));
  });
});

describe('resolveGpu', () => {
  it('accepts ids, labels and the plan aliases', () => {
    expect(resolveGpu('a100-40g')?.memoryGB).toBe(40);
    expect(resolveGpu('A100-40GB')?.memoryGB).toBe(40);
    expect(resolveGpu('A100 (80 GB)')?.memoryGB).toBe(80);
    expect(resolveGpu('T4')?.memoryGB).toBe(16);
    expect(resolveGpu('h100')?.memoryGB).toBe(80);
    expect(resolveGpu('rtx-4090')?.memoryGB).toBe(24);
    expect(resolveGpu('abacus')).toBeNull();
  });
});

describe('describeChangeSpec', () => {
  it('is one line a person can read', () => {
    const spec = readChangeSpec({ adapter: { peft: 'lora', rank: 16, targets: ['q_proj', 'v_proj'] }, quant: 'int8', serving: { gpu: 'a100-40g', promptTokens: 4096, genTokens: 512, batchSize: 4 }, constraints: { must_fit: 'A100-40GB', max_cost_usd: 20 } })!.spec;
    expect(describeChangeSpec(spec)).toBe('LORA r=16 on q_proj,v_proj · int8 · serve a100-40g 4608 tok × 4 · fit A100-40GB, ≤ $20');
    expect(describeChangeSpec(readChangeSpec({})!.spec)).toBe('full weights');
  });
});
