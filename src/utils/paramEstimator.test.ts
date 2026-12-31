/** @vitest-environment node */
import { describe, it, expect } from 'vitest';
import { estimateLayerParams } from './paramEstimator';
import { componentRegistry } from '../components/MLComponents/componentRegistry';

/**
 * Non-LLM coverage audit guard. Each of these component types is param-bearing
 * but previously had NO case in estimateLayerParams (or read the wrong param
 * keys), so it silently returned 0 — quietly undercounting VAE / audio / DiT /
 * vision models. This test pins them to a sane non-zero estimate using each
 * type's REAL registry defaultParams, so a future regression to 0 fails loudly.
 */
describe('estimateLayerParams: non-LLM coverage (no silent zeros)', () => {
  // [type, extraParams override, inputShape, human note]
  const cases: Array<[string, Record<string, any>, number[] | undefined, string]> = [
    ['crossAttention', {}, undefined, 'Q/K/V/O = 4d²+4d'],
    ['coAttention', {}, undefined, 'co-attention projections'],
    ['linearAttention', {}, undefined, 'linear-kernel attention'],
    ['localAttention', {}, undefined, 'windowed attention'],
    ['deformableConv2d', {}, [1, 16, 32, 32], 'main kernel weights'],
    ['dilatedConv2d', {}, [1, 16, 32, 32], 'dilation ≠ more params'],
    ['invResidualBlock', {}, undefined, 'MBConv expand/dw/project'],
    ['learnedPositionalEmbedding', {}, undefined, 'maxLen × embedDim table'],
    ['segmentEmbedding', {}, undefined, 'numSegments × dim table'],
    ['conformerBlock', {}, undefined, 'FFN×2 + MHSA + conv module'],
    ['mamba', {}, undefined, 'SSM projections'],
    ['relativePositionBias', {}, undefined, 'numBuckets × heads table'],
    ['fpn', {}, undefined, 'lateral + output convs'],
    ['timeEmbedding', {}, undefined, 'sinusoidal + MLP'],
    ['lmHead', {}, [1, 768], 'd × vocab projection'],
    ['adaIN', {}, undefined, 'affine scale + shift'],
    ['tabnet', {}, undefined, 'feature/decision FCs (was reading wrong keys)'],
  ];

  for (const [type, extra, shape, note] of cases) {
    it(`${type} → non-zero (${note})`, () => {
      const def = componentRegistry[type as keyof typeof componentRegistry];
      expect(def, `registry is missing "${type}"`).toBeTruthy();
      const params = { ...def!.defaultParams, ...extra };
      const n = estimateLayerParams(type as any, params, shape);
      expect(n, `${type} returned 0, param-bearing type is uncounted`).toBeGreaterThan(0);
    });
  }

  it('embedding-table types match vocab×dim exactly', () => {
    expect(estimateLayerParams('learnedPositionalEmbedding' as any, { maxLen: 512, embedDim: 768 }, undefined)).toBe(512 * 768);
    expect(estimateLayerParams('segmentEmbedding' as any, { numSegments: 2, embeddingDim: 768 }, undefined)).toBe(2 * 768);
    expect(estimateLayerParams('relativePositionBias' as any, { numHeads: 8, numBuckets: 32 }, undefined)).toBe(8 * 32);
  });

  it('lmHead scales with the upstream feature dim (and has no vocab bias by default)', () => {
    const small = estimateLayerParams('lmHead' as any, { vocabSize: 32000 }, [1, 1024]);
    const big = estimateLayerParams('lmHead' as any, { vocabSize: 32000 }, [1, 4096]);
    expect(big).toBeGreaterThan(small);
    // Modern LMs (GPT-2, LLaMA, T5) project to vocab WITHOUT a bias.
    expect(small).toBe(1024 * 32000);
    expect(estimateLayerParams('lmHead' as any, { vocabSize: 32000, bias: true }, [1, 1024]))
      .toBe(1024 * 32000 + 32000);
  });
});

/**
 * Parity against hand-computed PyTorch counts under the BATCHLESS shape
 * convention ([C,H,W] / [C,L] / [seq,dim]). The channel dim is index 0; the
 * old code read index 1 (NCHW-with-batch) and counted H as channels: 8096
 * instead of 320 for simple-cnn's first conv.
 */
describe('estimateLayerParams: hand-computed parity (batchless shapes)', () => {
  it('conv2d 1→32 k3 on [1,28,28] = 320 (torch: 1*32*3*3 + 32)', () => {
    expect(estimateLayerParams('conv2d', { outChannels: 32, kernelSize: 3 }, [1, 28, 28])).toBe(320);
  });

  it('conv1d 12→64 k7 on [12,5000] = 5440 (torch: 12*64*7 + 64)', () => {
    expect(estimateLayerParams('conv1d', { outChannels: 64, kernelSize: 7 }, [12, 5000])).toBe(12 * 64 * 7 + 64);
  });

  it('conv3d 3→16 k3 on [3,8,32,32] = 1312 (torch: 3*16*27 + 16)', () => {
    expect(estimateLayerParams('conv3d', { outChannels: 16, kernelSize: 3 }, [3, 8, 32, 32])).toBe(3 * 16 * 27 + 16);
  });

  it('linear 6272→128 = 802944 (torch: 6272*128 + 128)', () => {
    expect(estimateLayerParams('linear', { outFeatures: 128 }, [6272])).toBe(6272 * 128 + 128);
  });

  it('embedding 30000×128 = 3.84M', () => {
    expect(estimateLayerParams('embedding', { numEmbeddings: 30000, embeddingDim: 128 }, [1, 64])).toBe(30000 * 128);
  });

  it('bidirectional lstm doubles, and stacked layers consume the doubled width', () => {
    const H = 128, I = 64;
    const uni = estimateLayerParams('lstm', { hiddenSize: H, numLayers: 1 }, [16, I]);
    const bi = estimateLayerParams('lstm', { hiddenSize: H, numLayers: 1, bidirectional: true }, [16, I]);
    expect(uni).toBe(4 * (I * H + H * H + 2 * H));
    expect(bi).toBe(2 * uni);
    // Two stacked bidirectional layers: layer 1 sees the 2H concat stream.
    const bi2 = estimateLayerParams('lstm', { hiddenSize: H, numLayers: 2, bidirectional: true }, [16, I]);
    expect(bi2).toBe(bi + 2 * 4 * (2 * H * H + H * H + 2 * H));
    // bidirectionalLSTM honours numLayers the same way.
    const biLstm2 = estimateLayerParams('bidirectionalLSTM', { hiddenSize: H, numLayers: 2, inputSize: I }, undefined);
    expect(biLstm2).toBe(bi2);
  });

  it('gat counts the registry numHeads key (was reading a non-existent "heads")', () => {
    const one = estimateLayerParams('gat', { inFeatures: 64, outFeatures: 64, numHeads: 1 }, undefined);
    const eight = estimateLayerParams('gat', { inFeatures: 64, outFeatures: 64, numHeads: 8 }, undefined);
    expect(eight).toBe(8 * one);
  });

  it('simple-cnn template total matches the hand-computed 804,554', () => {
    // Mirrors public/templates/simple-cnn: [1,28,28] → conv(1→32,k3,p1) →
    // maxpool(2) → flatten → linear(6272→128) → linear(128→10).
    // Hand-computed torch counts: 320 + 802,944 + 1,290 = 804,554.
    const chain: Array<[string, Record<string, any>, number[]]> = [
      ['conv2d', { outChannels: 32, kernelSize: 3, stride: 1, padding: 1 }, [1, 28, 28]],
      ['maxpool2d', { kernelSize: 2, stride: 2 }, [32, 28, 28]],
      ['flatten', {}, [32, 14, 14]],
      ['linear', { outFeatures: 128 }, [6272]],
      ['linear', { outFeatures: 10 }, [128]],
    ];
    let shape: number[] = [1, 28, 28];
    let total = 0;
    for (const [type, params, expectedIn] of chain) {
      expect(shape, `input shape drifted before ${type}`).toEqual(expectedIn);
      total += estimateLayerParams(type as any, params, shape);
      shape = componentRegistry[type as keyof typeof componentRegistry]!.computeOutputShape(shape, params) as number[];
    }
    expect(total).toBe(804554);
  });
});
