import { describe, it, expect } from 'vitest';
import { parseOomMessage, diagnoseOom } from './oomDiagnosis';

// Verbatim shapes of the two message wordings PyTorch has printed.
const TORCH2 = `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has a total capacity of 23.68 GiB of which 1.23 GiB is free. Including non-PyTorch memory, this process has 22.44 GiB memory in use. Of the allocated memory 20.10 GiB is allocated by PyTorch, and 1.89 GiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.`;
const TORCH1 = `RuntimeError: CUDA out of memory. Tried to allocate 20.00 MiB (GPU 0; 14.76 GiB total capacity; 13.45 GiB already allocated; 9.75 MiB free; 13.70 GiB reserved in total by PyTorch)`;
const GiB = 1024 ** 3 / 1e9;

describe('parseOomMessage', () => {
  it('reads the PyTorch 2 wording', () => {
    const m = parseOomMessage(TORCH2)!;
    expect(m.format).toBe('torch2');
    expect(m.triedGb).toBeCloseTo(2 * GiB, 6);
    expect(m.totalGb).toBeCloseTo(23.68 * GiB, 6);
    expect(m.allocatedGb).toBeCloseTo(20.1 * GiB, 6);
    expect(m.reservedUnallocatedGb).toBeCloseTo(1.89 * GiB, 6);
  });

  it('reads the PyTorch 1 wording', () => {
    const m = parseOomMessage(TORCH1)!;
    expect(m.format).toBe('torch1');
    expect(m.triedGb).toBeCloseTo(20 * (1024 ** 2) / 1e9, 6);
    expect(m.reservedUnallocatedGb).toBeCloseTo((13.7 - 13.45) * GiB, 6);
  });

  it('refuses text that is not an OOM', () => {
    expect(parseOomMessage('RuntimeError: mat1 and mat2 shapes cannot be multiplied')).toBeNull();
  });

  it('sums memory held by other processes', () => {
    const m = parseOomMessage(TORCH2.replace('Including non-PyTorch memory', 'Process 4242 has 6.00 GiB memory in use. Including non-PyTorch memory'))!;
    expect(m.otherProcessesGb).toBeCloseTo(6 * GiB, 6);
  });
});

describe('diagnoseOom', () => {
  it('says too big for the card first, with a batch that fits and accumulation that keeps the effective batch', () => {
    const d = diagnoseOom(TORCH2, { predictedPeakGb: 30, footprintGb: 6, activationPerSampleGb: 0.75, batch: 32 });
    expect(d.cause).toBe('too-big-for-card');
    const first = d.fixes[0];
    expect(first.action).toMatch(/^batch \d+ with gradient accumulation of \d+ steps$/);
    const [, b, acc] = /batch (\d+) with gradient accumulation of (\d+)/.exec(first.action)!.map(Number);
    expect((6 + 0.75 * b) * 1.15).toBeLessThanOrEqual(23.68 * GiB);
    expect(b * acc).toBe(32);
    expect(first.changesTraining).toBe(false);
  });

  it('does not offer checkpointing when weights, gradients and optimizer state alone overflow the card', () => {
    // flairNLP/flair#2364: xlm-roberta-large on a 4 GB card, where activations are a rounding error.
    const d = diagnoseOom(TORCH1.replace('14.76 GiB total capacity', '4.00 GiB total capacity'), { predictedPeakGb: 11.3, footprintGb: 11.26, activationPerSampleGb: 0.04, batch: 1 });
    expect(d.cause).toBe('too-big-for-card');
    expect(d.fixes.map(f => f.action).join(' | ')).not.toMatch(/checkpointing/);
    expect(d.fixes[0].action).toMatch(/shard the optimizer state/);
  });

  it('still offers checkpointing when the weights fit and activations are what overflows', () => {
    const d = diagnoseOom(TORCH2, { predictedPeakGb: 30, footprintGb: 6, activationPerSampleGb: 0.75, batch: 32 });
    expect(d.fixes.some(f => /checkpointing/.test(f.action))).toBe(true);
  });

  it('names fragmentation when the empty reserve is larger than the failing request', () => {
    const msg = TORCH2.replace('1.89 GiB is reserved by PyTorch but unallocated', '3.10 GiB is reserved by PyTorch but unallocated');
    const d = diagnoseOom(msg, { predictedPeakGb: 15 });
    expect(d.cause).toBe('fragmentation');
    expect(d.fixes[0].action).toContain('expandable_segments:True');
  });

  it('names another process before blaming the job', () => {
    const msg = TORCH2.replace('Including non-PyTorch memory', 'Process 4242 has 6.00 GiB memory in use. Including non-PyTorch memory');
    expect(diagnoseOom(msg, { predictedPeakGb: 12 }).cause).toBe('other-process');
  });

  it('matches a giant request to the logits over a large vocabulary', () => {
    const msg = TORCH2.replace('Tried to allocate 2.00 GiB', 'Tried to allocate 9.27 GiB').replace('1.89 GiB is reserved', '0.20 GiB is reserved');
    const d = diagnoseOom(msg, { predictedPeakGb: 12, batch: 8, seqLen: 2048, vocabSize: 151936 });
    expect(d.cause).toBe('large-logits');
    expect(d.fixes[0].action).toMatch(/chunks/);
  });

  it('when the plan says it fits, a late failure reads as growth during the run', () => {
    const msg = TORCH2.replace('1.89 GiB is reserved', '0.20 GiB is reserved');
    expect(diagnoseOom(msg, { predictedPeakGb: 12, step: 400 }).cause).toBe('grows-during-run');
    expect(diagnoseOom(msg, { predictedPeakGb: 12, step: 0 }).cause).toBe('undeclared-memory');
  });

  it('asks for the job facts instead of guessing when it has only the message', () => {
    const msg = TORCH2.replace('1.89 GiB is reserved', '0.20 GiB is reserved');
    const d = diagnoseOom(msg);
    expect(d.cause).toBe('unknown');
    expect(d.summary).toMatch(/Give the model, batch and sequence length/);
  });

  it('keeps the effective batch exactly when the batch has no convenient divisor', () => {
    const d = diagnoseOom(TORCH2, { predictedPeakGb: 30, footprintGb: 6, activationPerSampleGb: 0.4, batch: 64 });
    const [, b, acc] = /batch (\d+) with gradient accumulation of (\d+)/.exec(d.fixes[0].action)!.map(Number);
    expect(b * acc).toBe(64);
    expect((6 + 0.4 * b) * 1.15).toBeLessThanOrEqual(23.68 * (1024 ** 3) / 1e9);
  });

  it('never words a fix as a saving or a percentage of a bill', () => {
    for (const d of [diagnoseOom(TORCH2, { predictedPeakGb: 30, footprintGb: 20, activationPerSampleGb: 0.3, batch: 32 }), diagnoseOom(TORCH1)]) {
      expect(JSON.stringify(d)).not.toMatch(/sav(e|ed|ing)|[\u2013\u2014]/i);
    }
  });
});
