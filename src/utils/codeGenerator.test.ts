import { describe, it, expect, vi } from 'vitest';
import { generatePyTorchCode, generateKerasCode } from './codeGenerator';
import type { ModelArchitecture, MLComponent, ComponentConnection } from '@/types';

const comp = (id: string, type: any, params: Record<string, any> = {}): MLComponent =>
  ({ id, type, name: id, position: { x: 0, y: 0 }, params, inputs: [], outputs: [] });
const conn = (from: string, to: string): ComponentConnection =>
  ({ id: `c-${from}-${to}`, from, to, fromPort: 'bottom', toPort: 'top' });

const model: ModelArchitecture = {
  id: 'm', name: 'GenNet',
  components: [
    comp('in', 'input', { shape: [256] }),
    comp('fc1', 'linear', { inFeatures: 256, outFeatures: 128 }),
    comp('act', 'relu'),
    comp('fc2', 'linear', { inFeatures: 128, outFeatures: 10 }),
    comp('out', 'output'),
  ],
  connections: [conn('in', 'fc1'), conn('fc1', 'act'), conn('act', 'fc2'), conn('fc2', 'out')],
  groups: [],
};

describe('generatePyTorchCode', () => {
  it('returns a placeholder comment for an empty model', () => {
    expect(generatePyTorchCode({ id: 'e', name: 'e', components: [], connections: [], groups: [] }))
      .toContain('# No components in model');
  });

  it('emits an importable nn.Module with a forward pass', () => {
    const code = generatePyTorchCode(model);
    expect(code).toContain('import torch');
    expect(code).toContain('import torch.nn as nn');
    expect(code).toMatch(/class \w+\(nn\.Module\):/);
    expect(code).toMatch(/def forward\(self/);
    expect(code).toMatch(/nn\.Linear/);
  });

  it('is deterministic', () => {
    expect(generatePyTorchCode(model)).toBe(generatePyTorchCode(model));
  });

  it('emits functional activations without warning "No layer code"', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const code = generatePyTorchCode(model); // model contains a standalone relu
    // relu is emitted functionally in the forward pass, not declared in __init__
    expect(code).toMatch(/F\.relu/);
    expect(code).not.toMatch(/self\.act = /); // no nn.Module declaration for relu
    const spurious = warn.mock.calls.filter(c => String(c[0]).includes('No layer code for component type: "relu"'));
    expect(spurious).toHaveLength(0);
    warn.mockRestore();
  });
});

describe('tuple-valued spatial params', () => {
  // kernel_size=(1, 64) is ordinary torch, and a raw template literal turned
  // [1, 64] into the bare text `1,64`. That lands inside the call as two
  // positional arguments, so the exported file was a SyntaxError before it ever
  // reached a GPU: nn.Conv2d(1, 8, kernel_size=1,64, stride=1, padding=0,32).
  const tupleModel: ModelArchitecture = {
    id: 't', name: 'TupleNet',
    components: [
      comp('in', 'input', { shape: [1, 22, 1000] }),
      comp('tconv', 'conv2d', { outChannels: 8, kernelSize: [1, 64], stride: 1, padding: [0, 32] }),
      comp('pool', 'avgpool2d', { kernelSize: [1, 4], stride: [1, 4] }),
      comp('out', 'output'),
    ],
    connections: [conn('in', 'tconv'), conn('tconv', 'pool'), conn('pool', 'out')],
    groups: [],
  };

  it('emits a Python tuple, not two positional arguments', () => {
    const code = generatePyTorchCode(tupleModel);
    expect(code).toContain('kernel_size=(1, 64)');
    expect(code).toContain('padding=(0, 32)');
    expect(code).toContain('kernel_size=(1, 4)');
    expect(code).not.toMatch(/kernel_size=\d+,\d+/);
    expect(code).not.toMatch(/padding=\d+,\d+/);
  });

  it('leaves scalar params exactly as they were', () => {
    expect(generatePyTorchCode(model)).not.toContain('kernel_size=(');
  });

  it('carries the tuple through the Keras exporter as well', () => {
    const code = generateKerasCode(tupleModel);
    expect(code).toContain('kernel_size=(1, 64)');
    expect(code).not.toMatch(/kernel_size=\d+,\d+/);
  });
});

describe('recurrent layers and returnSequences', () => {
  const rnnModel = (params: Record<string, any>): ModelArchitecture => ({
    id: 'r', name: 'RecNet',
    components: [
      comp('in', 'input', { shape: [50, 32] }),
      comp('rec', 'lstm', { inFeatures: 32, hiddenSize: 64, ...params }),
      comp('head', 'linear', { inFeatures: 64, outFeatures: 5 }),
      comp('out', 'output'),
    ],
    connections: [conn('in', 'rec'), conn('rec', 'head'), conn('head', 'out')],
    groups: [],
  });

  it('takes the last step when returnSequences is false, as Keras already did', () => {
    expect(generatePyTorchCode(rnnModel({ returnSequences: false }))).toContain('[0][:, -1, :]');
    expect(generateKerasCode(rnnModel({ returnSequences: false }))).toContain('return_sequences=False');
  });

  it('keeps the whole sequence otherwise', () => {
    expect(generatePyTorchCode(rnnModel({}))).not.toContain('[:, -1, :]');
    expect(generatePyTorchCode(rnnModel({ returnSequences: true }))).not.toContain('[:, -1, :]');
  });
});

describe('generateKerasCode', () => {
  it('emits a TensorFlow/Keras program', () => {
    const code = generateKerasCode(model);
    expect(code.toLowerCase()).toContain('tensorflow');
    expect(code).toMatch(/keras/i);
  });

  it('is deterministic', () => {
    expect(generateKerasCode(model)).toBe(generateKerasCode(model));
  });
});
