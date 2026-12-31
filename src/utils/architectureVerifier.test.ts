/** @vitest-environment node */
import { describe, it, expect } from 'vitest';
import { verifyImportedArchitecture, type ImportSource } from './architectureVerifier';
import type { MLComponent, ModelArchitecture } from '@/types';

function comp(overrides: Partial<MLComponent> & Pick<MLComponent, 'type'>): MLComponent {
  return {
    id: overrides.id ?? `c-${Math.random().toString(36).slice(2, 9)}`,
    type: overrides.type,
    name: overrides.name ?? overrides.type,
    position: overrides.position ?? { x: 0, y: 0 },
    params: overrides.params ?? {},
    inputs: overrides.inputs ?? [],
    outputs: overrides.outputs ?? [],
    inputShape: overrides.inputShape,
    outputShape: overrides.outputShape,
  };
}

function arch(components: MLComponent[]): ModelArchitecture {
  return { id: 't', name: 'test', components, connections: [] };
}

const hfSource = (modelId: string, cfg?: Record<string, unknown>): ImportSource => ({
  kind: 'hf',
  modelId,
  config: cfg as any,
});

describe('verifyImportedArchitecture', () => {
  it('rejects null import', () => {
    const r = verifyImportedArchitecture(null, { kind: 'paper' });
    expect(r.ok).toBe(false);
    expect(r.reason).toMatch(/null/i);
  });

  it('rejects an input+output stub (the HF degenerate case)', () => {
    const r = verifyImportedArchitecture(
      arch([comp({ type: 'input' }), comp({ type: 'output' })]),
      hfSource('foo/bar', { model_type: 'mysteryarch' }),
    );
    expect(r.ok).toBe(false);
    expect(r.details).toMatch(/degenerate-graph/);
    expect(r.reason).toMatch(/HF model "foo\/bar"/);
    expect(r.metrics.bodyComponents).toBe(0);
  });

  it('rejects a body of activations + reshape with zero learnable params', () => {
    const r = verifyImportedArchitecture(
      arch([
        comp({ type: 'input' }),
        comp({ type: 'relu' }),
        comp({ type: 'flatten' }),
        comp({ type: 'output' }),
      ]),
      { kind: 'code', filename: 'model.py' },
    );
    expect(r.ok).toBe(false);
    expect(r.details).toMatch(/zero-params/);
  });

  it('accepts a small but real graph (linear + linear)', () => {
    const r = verifyImportedArchitecture(
      arch([
        comp({ type: 'input' }),
        comp({ type: 'linear', params: { inFeatures: 128, outFeatures: 64 } }),
        comp({ type: 'linear', params: { inFeatures: 64, outFeatures: 10 } }),
        comp({ type: 'output' }),
      ]),
      { kind: 'code' },
    );
    expect(r.ok).toBe(true);
    expect(r.metrics.bodyComponents).toBe(2);
    expect(r.metrics.paramEstimate).toBeGreaterThan(0);
  });

  it('unwraps { architecture } envelope (onnx / safetensors result shape)', () => {
    const wrapped = {
      architecture: arch([
        comp({ type: 'input' }),
        comp({ type: 'linear', params: { inFeatures: 32, outFeatures: 16 } }),
        comp({ type: 'linear', params: { inFeatures: 16, outFeatures: 4 } }),
      ]),
    };
    const r = verifyImportedArchitecture(wrapped, { kind: 'onnx', filename: 'm.onnx' });
    expect(r.ok).toBe(true);
  });

  it('HF: flags block-count undercount vs config.num_hidden_layers', () => {
    // Config says 32 layers, graph has 2 attention blocks → way short.
    const body: MLComponent[] = [comp({ type: 'input' })];
    for (let i = 0; i < 2; i++) {
      body.push(comp({ type: 'multiHeadAttention', params: { hiddenDim: 4096, numHeads: 32 } }));
      body.push(comp({ type: 'feedForward', params: { hiddenDim: 4096, ffDim: 11008 } }));
    }
    body.push(comp({ type: 'output' }));
    const r = verifyImportedArchitecture(
      arch(body),
      hfSource('meta-llama/Meta-Llama-3-8B', { num_hidden_layers: 32, hidden_size: 4096 }),
    );
    expect(r.ok).toBe(false);
    expect(r.details).toMatch(/block-count-mismatch/);
    expect(r.metrics.transformerBlockCount).toBe(2);
  });

  it('HF: accepts when block count matches claimed num_hidden_layers', () => {
    const body: MLComponent[] = [comp({ type: 'input' })];
    for (let i = 0; i < 32; i++) {
      body.push(comp({ type: 'multiHeadAttention', params: { hiddenDim: 4096, numHeads: 32 } }));
      body.push(comp({ type: 'feedForward', params: { hiddenDim: 4096, ffDim: 11008 } }));
    }
    body.push(comp({ type: 'output' }));
    const r = verifyImportedArchitecture(
      arch(body),
      hfSource('meta-llama/Meta-Llama-3-8B', { num_hidden_layers: 32, hidden_size: 4096 }),
    );
    expect(r.ok).toBe(true);
    expect(r.metrics.transformerBlockCount).toBe(32);
  });

  it('HF: tolerates overcount (encoder-decoder splits attention)', () => {
    // Config says 6 hidden layers, graph has 18 attention blocks (encoder + decoder + cross) → fine.
    const body: MLComponent[] = [comp({ type: 'input' })];
    for (let i = 0; i < 18; i++) {
      body.push(comp({ type: 'multiHeadAttention', params: { hiddenDim: 512, numHeads: 8 } }));
    }
    body.push(comp({ type: 'output' }));
    const r = verifyImportedArchitecture(
      arch(body),
      hfSource('openai/whisper-tiny', { num_hidden_layers: 6, hidden_size: 512 }),
    );
    expect(r.ok).toBe(true);
  });

  it('HF: tolerates ~50% undercount (just under the threshold)', () => {
    const body: MLComponent[] = [comp({ type: 'input' })];
    // 16 of claimed 32 → exactly at floor(32/2)=16, should pass.
    for (let i = 0; i < 16; i++) {
      body.push(comp({ type: 'multiHeadAttention', params: { hiddenDim: 4096, numHeads: 32 } }));
    }
    body.push(comp({ type: 'output' }));
    const r = verifyImportedArchitecture(
      arch(body),
      hfSource('foo/bar', { num_hidden_layers: 32 }),
    );
    expect(r.ok).toBe(true);
  });

  it('skips HF block-count check when config is absent', () => {
    const body: MLComponent[] = [
      comp({ type: 'input' }),
      comp({ type: 'linear', params: { inFeatures: 10, outFeatures: 10 } }),
      comp({ type: 'linear', params: { inFeatures: 10, outFeatures: 2 } }),
      comp({ type: 'output' }),
    ];
    const r = verifyImportedArchitecture(arch(body), { kind: 'hf', modelId: 'x/y' });
    expect(r.ok).toBe(true);
  });

  it('skips HF block-count check when graph has no attention blocks (e.g. pure CNN)', () => {
    const body: MLComponent[] = [
      comp({ type: 'input' }),
      comp({ type: 'conv2d', params: { inChannels: 3, outChannels: 64, kernelSize: 7 } }),
      comp({ type: 'conv2d', params: { inChannels: 64, outChannels: 128, kernelSize: 3 } }),
      comp({ type: 'linear', params: { inFeatures: 128, outFeatures: 1000 } }),
      comp({ type: 'output' }),
    ];
    const r = verifyImportedArchitecture(
      arch(body),
      hfSource('microsoft/resnet-50', { num_hidden_layers: 50 }),
    );
    expect(r.ok).toBe(true);
  });

  it('source tag varies by kind', () => {
    const stub = arch([comp({ type: 'input' })]);
    expect(verifyImportedArchitecture(stub, { kind: 'paper', arxivId: '2402.12345' }).reason)
      .toMatch(/Paper 2402\.12345/);
    expect(verifyImportedArchitecture(stub, { kind: 'template', folder: 'resnet18' }).reason)
      .toMatch(/Template "resnet18"/);
    expect(verifyImportedArchitecture(stub, { kind: 'safetensors', filename: 'm.safetensors' }).reason)
      .toMatch(/Safetensors "m\.safetensors"/);
  });
});
