import { describe, it, expect } from 'vitest';
import { estimateLayerFlops, fmtFlops, fmtBytes } from './flopsEstimator';

describe('estimateLayerFlops', () => {
  it('linear: inFeatures * outFeatures * batch (MACs)', () => {
    // [.., 256] -> [.., 128], no batch dims
    expect(estimateLayerFlops('linear', { inFeatures: 256, outFeatures: 128 }, [256], [128]))
      .toBe(256 * 128);
  });

  it('linear: multiplies through leading (batch/seq) dims of the output', () => {
    // seq=10 tokens, 256 -> 128
    expect(estimateLayerFlops('linear', { inFeatures: 256, outFeatures: 128 }, [10, 256], [10, 128]))
      .toBe(256 * 128 * 10);
  });

  it('linear: falls back to shapes when params are absent', () => {
    expect(estimateLayerFlops('linear', {}, [64], [32])).toBe(64 * 32);
  });

  it('conv2d: (Cin/groups) * Cout * kH * kW * Hout * Wout', () => {
    const macs = estimateLayerFlops(
      'conv2d',
      { inChannels: 3, outChannels: 16, kernelSize: 3, groups: 1 },
      [3, 32, 32],
      [16, 30, 30],
    );
    expect(macs).toBe((3 / 1) * 16 * 3 * 3 * 30 * 30);
  });

  it('conv2d: grouped conv divides by groups', () => {
    const full = estimateLayerFlops('conv2d', { inChannels: 16, outChannels: 16, kernelSize: 3, groups: 1 }, [16, 8, 8], [16, 8, 8]);
    const grouped = estimateLayerFlops('conv2d', { inChannels: 16, outChannels: 16, kernelSize: 3, groups: 4 }, [16, 8, 8], [16, 8, 8]);
    expect(grouped).toBe(full / 4);
  });

  it('structural / unknown layer types cost 0 MACs', () => {
    expect(estimateLayerFlops('dropout', {}, [128], [128])).toBe(0);
    expect(estimateLayerFlops('flatten', {}, [128], [128])).toBe(0);
    expect(estimateLayerFlops('input', {}, [128], [128])).toBe(0);
    expect(estimateLayerFlops('totallyMadeUp', {}, [1], [1])).toBe(0);
  });
});

describe('fmtFlops', () => {
  it('returns an em-dash placeholder for non-positive / non-finite', () => {
    expect(fmtFlops(0)).toBe(', ');
    expect(fmtFlops(-5)).toBe(', ');
    expect(fmtFlops(NaN)).toBe(', ');
    expect(fmtFlops(Infinity)).toBe(', ');
  });

  it('scales with T / G / M / K suffixes', () => {
    expect(fmtFlops(2.5e12)).toBe('2.50 T');
    expect(fmtFlops(3.2e9)).toBe('3.20 G');
    expect(fmtFlops(4.5e6)).toBe('4.5 M');
    expect(fmtFlops(7.8e3)).toBe('7.8 K');
    expect(fmtFlops(512)).toBe('512');
  });
});

describe('fmtBytes', () => {
  it('returns a placeholder for non-positive', () => {
    expect(fmtBytes(0)).toBe(', ');
    expect(fmtBytes(-1)).toBe(', ');
  });

  it('scales with GB / MB / KB / B suffixes', () => {
    expect(fmtBytes(2 * 1_073_741_824)).toBe('2.00 GB');
    expect(fmtBytes(3 * 1_048_576)).toBe('3.0 MB');
    expect(fmtBytes(4 * 1_024)).toBe('4.0 KB');
    expect(fmtBytes(512)).toBe('512 B');
  });
});
