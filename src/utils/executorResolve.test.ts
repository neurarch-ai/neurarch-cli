/**
 * The preview surfaces must resolve a type to exactly what the executor will.
 *
 * This file exists because that promise, which is the first paragraph of
 * `executorResolve.ts`, was false for as long as anyone had checked. The old
 * longest-substring rule here resolved `maxPool2d` to `adaptiveMaxPool2d`, a
 * layer that takes an output size instead of a kernel and stride, while
 * `modelStore.applyAgentActions` resolved the same string to `maxpool2d`
 * through `@neurarch/graph-core`. `graph-core` carries a comment describing
 * that exact bug and the fix; this copy never got it.
 *
 * So the guardrail gate and the shape sandbox were checking a different graph
 * from the one that would land. A gate that reports on a graph nobody runs is
 * worse than no gate at all.
 *
 * The drift test below is the one that matters. It walks the aliases an agent
 * actually writes (PyTorch class names, snake_case, the paper's spelling) and
 * asserts both resolvers agree, so a future edit to either side fails here
 * rather than silently in a preview somebody trusted.
 */
import { describe, expect, it } from 'vitest';
import { resolveComponentType } from '@neurarch/graph-core';
import { componentRegistry } from '@/components/MLComponents/componentRegistry';
import { normalizeComponentType, uniqueNameIn } from './executorResolve';

/** What an LLM writes when it means one of our layers. */
const ALIASES = [
  'maxPool2d', 'MaxPool2D', 'max_pool_2d', 'maxpool2d',
  'avgPool2d', 'AvgPool2D', 'avg_pool_2d',
  'globalAvgPool2d', 'global_avg_pool_2d', 'GlobalAvgPool2D',
  'adaptiveAvgPool2d', 'adaptiveMaxPool2d',
  'batchNorm', 'BatchNorm2d', 'batch_norm',
  'layerNorm', 'LayerNorm', 'layer_norm',
  'conv2d', 'Conv2D', 'conv_2d',
  'linear', 'Linear', 'relu', 'ReLU', 'gelu', 'GELU',
  'dropout', 'Dropout', 'flatten', 'Flatten',
  'multiHeadAttention', 'MultiHeadAttention', 'multi_head_attention',
  'positionalEncoding', 'embedding', 'softmax',
];

describe('normalizeComponentType agrees with the executor', () => {
  it.each(ALIASES)('%s resolves the same on both paths', (alias) => {
    const executor = resolveComponentType(alias);
    const preview = normalizeComponentType(alias);
    // The executor falls back to the raw string for an unresolvable type, and
    // so must the preview: that is what makes the sandbox's later "unknown
    // layer type" finding describe the graph the store would hold.
    const expected = executor && executor in componentRegistry ? executor : (alias in componentRegistry ? alias : alias);
    expect(preview).toBe(expected);
  });

  it('resolves max pooling to max pooling, not to adaptive max pooling', () => {
    // The specific regression. Adaptive pooling takes an output size where max
    // pooling takes a kernel and a stride, so the substituted layer computes a
    // different output shape from the same params: the sandbox would verify a
    // shape the trainer never produces.
    expect(normalizeComponentType('maxPool2d')).toBe('maxpool2d');
    expect(normalizeComponentType('MaxPool2D')).toBe('maxpool2d');
    expect(normalizeComponentType('max_pool_2d')).toBe('maxpool2d');
    expect(normalizeComponentType('avgPool2d')).toBe('avgpool2d');
  });

  it('leaves a genuinely unknown type alone rather than guessing', () => {
    // The old substring rule would happily match a fragment of some longer
    // registered type. A confident wrong answer here becomes a layer the user
    // never asked for, applied without an error.
    expect(normalizeComponentType('quantumConvolver9000')).toBe('quantumConvolver9000');
    expect(normalizeComponentType('')).toBe('');
  });

  it('never returns a type the registry cannot render', () => {
    for (const alias of ALIASES) {
      const t = normalizeComponentType(alias);
      if (t !== alias) expect(t in componentRegistry, `${alias} -> ${t} is not in the registry`).toBe(true);
    }
  });
});

describe('uniqueNameIn', () => {
  it('suffixes from 1 and skips the taken ones', () => {
    expect(uniqueNameIn('relu', new Set())).toBe('relu');
    expect(uniqueNameIn('relu', new Set(['relu']))).toBe('relu_1');
    expect(uniqueNameIn('relu', new Set(['relu', 'relu_1']))).toBe('relu_2');
  });

  it('matches on lowercase, because the executor name map is keyed that way', () => {
    expect(uniqueNameIn('ReLU', new Set(['relu']))).toBe('ReLU_1');
  });
});
