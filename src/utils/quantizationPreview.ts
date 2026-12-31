/**
 * Quantization Preview
 *
 * Estimates model weight memory and per-layer sensitivity at different
 * numeric precisions: FP32 → FP16 → INT8 → INT4.
 *
 * "Sensitive" layers (BatchNorm, Softmax, first/last layers) are flagged
 * as risky to quantize aggressively.
 */

import type { ModelArchitecture } from '@/types';
import { estimateLayerParams } from '@/utils/paramEstimator';

export type Precision = 'fp32' | 'fp16' | 'int8' | 'int4';

const BITS: Record<Precision, number> = { fp32: 32, fp16: 16, int8: 8, int4: 4 };
const BYTES_PER_PARAM: Record<Precision, number> = { fp32: 4, fp16: 2, int8: 1, int4: 0.5 };

// Layer types that are hard/dangerous to quantize aggressively
const SENSITIVE_TYPES = new Set([
  'batchNorm', 'layerNorm', 'rmsNorm', 'instanceNorm', 'groupNorm',
  'softmax', 'sigmoid',
]);
// Input/output layers — keep at high precision in practice
const IO_TYPES = new Set(['input', 'output']);

export interface LayerQuantInfo {
  id: string;
  name: string;
  type: string;
  params: number;
  bytes: Record<Precision, number>;
  quantizable: boolean;
  sensitivityNote?: string;
  /** 0=easy, 1=moderate, 2=risky */
  sensitivity: 0 | 1 | 2;
}

export interface QuantPreviewResult {
  layers: LayerQuantInfo[];
  totalParams: number;
  totalBytes: Record<Precision, number>;
  /** Fraction of params that are safe to quantize at INT8 */
  int8SafeFraction: number;
}

export function computeQuantPreview(model: ModelArchitecture): QuantPreviewResult {
  const layers: LayerQuantInfo[] = [];
  let totalParams = 0;
  let int8SafeParams = 0;

  const components = model.components;
  const isFirst = (idx: number) => idx === 0 || components[idx - 1]?.type === 'input';
  const isLast  = (idx: number) => idx === components.length - 1 || components[idx + 1]?.type === 'output';

  components.forEach((comp, idx) => {
    const params = estimateLayerParams(comp.type, comp.params, comp.inputShape as number[] | undefined);
    totalParams += params;

    const isSensitive = SENSITIVE_TYPES.has(comp.type);
    const isIO = IO_TYPES.has(comp.type);
    const isEdge = isFirst(idx) || isLast(idx);

    let sensitivity: 0 | 1 | 2 = 0;
    let sensitivityNote: string | undefined;
    let quantizable = true;

    if (isIO) {
      sensitivity = 1;
      sensitivityNote = 'I/O layers, keep FP32 for numerical stability';
      quantizable = false;
    } else if (isSensitive) {
      sensitivity = 2;
      sensitivityNote = 'Normalization/softmax layers are numerically sensitive';
      quantizable = false;
    } else if (isEdge) {
      sensitivity = 1;
      sensitivityNote = 'First/last layers, FP16 recommended, INT8 may reduce accuracy';
    }

    if (quantizable && sensitivity === 0) int8SafeParams += params;

    const bytes: Record<Precision, number> = {
      fp32: params * BYTES_PER_PARAM.fp32,
      fp16: params * BYTES_PER_PARAM.fp16,
      int8: params * BYTES_PER_PARAM.int8,
      int4: params * BYTES_PER_PARAM.int4,
    };

    layers.push({ id: comp.id, name: comp.name || comp.type, type: comp.type, params, bytes, quantizable, sensitivityNote, sensitivity });
  });

  const totalBytes: Record<Precision, number> = { fp32: 0, fp16: 0, int8: 0, int4: 0 };
  for (const p of ['fp32', 'fp16', 'int8', 'int4'] as Precision[]) {
    totalBytes[p] = layers.reduce((s, l) => s + l.bytes[p], 0);
  }

  return {
    layers,
    totalParams,
    totalBytes,
    int8SafeFraction: totalParams > 0 ? int8SafeParams / totalParams : 0,
  };
}

export function fmtBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes.toFixed(0)} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 ** 3) return `${(bytes / (1024 ** 2)).toFixed(1)} MB`;
  return `${(bytes / (1024 ** 3)).toFixed(2)} GB`;
}

export const PRECISION_LABELS: Record<Precision, string> = {
  fp32: 'FP32 (full)', fp16: 'FP16 (half)', int8: 'INT8', int4: 'INT4 (AWQ/GPTQ)',
};

export const PRECISION_COLORS: Record<Precision, string> = {
  fp32: '#7c5cff', fp16: '#10b981', int8: '#f59e0b', int4: '#7c5cff',
};

export function getBits(p: Precision): number { return BITS[p]; }
