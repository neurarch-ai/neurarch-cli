import { describe, it, expect } from 'vitest';
import { inputContractOf, checkDataFit, readDataSpec } from './configDataFit';
import type { ModelArchitecture } from '../types';

const graph = (components: Array<{ type: string; params?: Record<string, unknown> }>) =>
  ({ id: 'g', name: 'g', components: components.map((c, i) => ({ id: `c${i}`, name: c.type, ...c })), connections: [] }) as unknown as ModelArchitecture;

// Shapes the HF converter produces (probed from bert-base-uncased, Qwen3-0.6B, vit-base-patch16-224).
const bert = graph([
  { type: 'input', params: { shape: [1, 512] } },
  { type: 'embedding', params: { vocabSize: 30522, embeddingDim: 768, maxSeqLen: 512 } },
  { type: 'learnedPositionalEmbedding', params: { maxLen: 512, embedDim: 768 } },
  { type: 'output' },
]);
const qwen = graph([
  { type: 'input', params: { shape: [1, 40960] } },
  { type: 'embedding', params: { vocabSize: 151936, embeddingDim: 1024, maxSeqLen: 40960 } },
  { type: 'rope' },
  { type: 'output' },
]);
const vit = graph([
  { type: 'input', params: { shape: [3, 224, 224] } },
  { type: 'patchEmbed', params: { imgSize: 224, patchSize: 16, embedDim: 768, inChans: 3, clsToken: true } },
  { type: 'learnedPositionalEmbedding', params: { maxLen: 197, embedDim: 768 } },
  { type: 'output' },
]);
const cnn = graph([
  { type: 'input', params: { shape: [1, 28, 28] } },
  { type: 'conv2d', params: { inChannels: 1, outChannels: 8 } },
  { type: 'flatten' },
  { type: 'linear', params: { inFeatures: 100, outFeatures: 10 } },
  { type: 'softmax' },
  { type: 'output' },
]);

const rules = (r: ReturnType<typeof checkDataFit>) => r.findings.map(f => `${f.severity}:${f.rule}`);

describe('inputContractOf', () => {
  it('reads a learned position table as a hard limit and RoPE as a soft one', () => {
    expect(inputContractOf(bert)).toMatchObject({ vocabSize: 30522, maxPositions: 512, positionKind: 'learned' });
    expect(inputContractOf(qwen)).toMatchObject({ vocabSize: 151936, maxPositions: 40960, positionKind: 'rotary' });
  });

  it('does not read a ViT patch table as a sequence limit', () => {
    expect(inputContractOf(vit)).toMatchObject({ maxPositions: null, imageSize: 224, channels: 3 });
  });

  it('takes labels from a classification config, and ignores the default num_labels of a base model', () => {
    expect(inputContractOf(bert, { architectures: ['BertForSequenceClassification'], id2label: { 0: 'neg', 1: 'pos' } }).numLabels).toBe(2);
    expect(inputContractOf(bert, { architectures: ['BertForMaskedLM'], num_labels: 2 }).numLabels).toBeNull();
  });

  it('reads a CNN head and input channels off the graph', () => {
    expect(inputContractOf(cnn)).toMatchObject({ numLabels: 10, channels: 1 });
  });
});

describe('checkDataFit', () => {
  it('blocks a sequence past a learned table and only warns past a rotary context', () => {
    expect(rules(checkDataFit(inputContractOf(bert), { seqLen: 1024 }))).toEqual(['block:seq-over-positions']);
    expect(rules(checkDataFit(inputContractOf(bert), { seqLen: 512 }))).toEqual([]);
    expect(rules(checkDataFit(inputContractOf(qwen), { seqLen: 65536 }))).toEqual(['warn:seq-over-context']);
  });

  it('blocks a tokenizer larger than the embedding, and accepts a smaller one (padded vocab)', () => {
    expect(rules(checkDataFit(inputContractOf(bert), { tokenizerSize: 30524 }))).toEqual(['block:tokenizer-over-vocab']);
    expect(rules(checkDataFit(inputContractOf(qwen), { tokenizerSize: 151669 }))).toEqual([]);
  });

  it('blocks more labels than the head, warns on fewer', () => {
    const c = inputContractOf(cnn);
    expect(rules(checkDataFit(c, { numClasses: 100 }))).toEqual(['block:labels-over-head']);
    expect(rules(checkDataFit(c, { numClasses: 5 }))).toEqual(['warn:labels-under-head']);
    expect(rules(checkDataFit(c, { numClasses: 10 }))).toEqual([]);
  });

  it('blocks an image size or channel count the first layer cannot take', () => {
    expect(rules(checkDataFit(inputContractOf(vit), { imageSize: 384, channels: 1 }))).toEqual(['block:image-size-mismatch', 'block:channels-mismatch']);
    expect(rules(checkDataFit(inputContractOf(cnn), { channels: 3 }))).toEqual(['block:channels-mismatch']);
  });

  it('says which checks ran and which could not, so no findings is never read as all clear', () => {
    const r = checkDataFit(inputContractOf(qwen), { seqLen: 2048, numClasses: 4, imageSize: 224 });
    expect(r.checked).toEqual(['sequence length']);
    expect(r.skipped.map(s => s.check)).toEqual(['label count', 'image size']);
  });
});

describe('template graphs (numEmbeddings, sinusoidal buffer)', () => {
  it('reads the app template spelling and blocks past the buffer', () => {
    const tpl = graph([
      { type: 'input', params: { shape: [512] } },
      { type: 'embedding', params: { numEmbeddings: 30522, embeddingDim: 768 } },
      { type: 'positionalEncoding', params: { maxLen: 512, embedDim: 768 } },
      { type: 'output' },
    ]);
    expect(inputContractOf(tpl)).toMatchObject({ vocabSize: 30522, maxPositions: 512, positionKind: 'buffer' });
    expect(rules(checkDataFit(inputContractOf(tpl), { seqLen: 1024, tokenizerSize: 30600 }))).toEqual(['block:seq-over-positions', 'block:tokenizer-over-vocab']);
  });
});

describe('readDataSpec', () => {
  it('reads snake and camel case and refuses a malformed field rather than ignoring it', () => {
    expect(readDataSpec({ seq_len: 4096, numClasses: '3' })).toEqual({ seqLen: 4096, numClasses: 3 });
    expect(readDataSpec({ seq_len: -1 })).toEqual({ error: '`data.seq_len` must be a positive integer.' });
    expect(readDataSpec('x')).toHaveProperty('error');
  });
});
