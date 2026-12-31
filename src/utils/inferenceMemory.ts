/**
 * inferenceMemory: the peak an inference (generation) job needs, and which
 * cards hold it.
 *
 * 17 of the 38 out-of-memory reports the 2026-10-17 replay could not size were
 * inference jobs, because every number the CLI printed was a training peak.
 * An inference job holds two things that scale with what it is asked to do:
 *
 *   weights   params x bytes at the stated precision (bf16 by default), read
 *             through `computeQuantPreview`, the same per-precision byte count
 *             the change record's serving line uses;
 *   KV cache  `kvBytesPerTokenForModel` (the one KV formula in the codebase,
 *             also behind `servingPlanner` and the change record) x (prompt +
 *             generated tokens) x batch. This is the cache at the LAST
 *             generated token, which is the peak; `planServing` sizes at the
 *             mid-generation average because it answers a throughput question.
 *   state     `recurrentStateBytesForModel` x batch: the fixed per-sequence
 *             state of Mamba / Mamba-2 / Gated DeltaNet layers, which do not
 *             grow with context and so add nothing to the per-token KV figure.
 *             Zero on an attention-only graph.
 *
 * No activation term. Inference keeps nothing for backward, and the codebase
 * has no calibrated transient (prefill working set) term: the plan's activation
 * factor was fitted on training peaks, and costEstimator's inference activation
 * reads near zero on a graph converted from a Hugging Face config. Rather than
 * borrow either, the result names what it leaves out.
 *
 * Pure: no network, no torch.
 */
import type { ModelArchitecture } from '@/types';
import { kvBytesPerTokenForModel, recurrentStateBytesForModel } from './costEstimator';
import { computeQuantPreview, type Precision } from './quantizationPreview';
import { PREFLIGHT_GPUS } from './preflightReport';
import { FIT_HEADROOM } from './modelPlan';

export type InferencePrecision = 'bf16' | 'fp16' | 'fp32' | 'int8' | 'int4';
export const INFERENCE_PRECISIONS: readonly InferencePrecision[] = ['bf16', 'fp16', 'fp32', 'int8', 'int4'];
export const DEFAULT_INFERENCE_PRECISION: InferencePrecision = 'bf16';
/** The change record's serving default, so two inference defaults do not exist. */
export const DEFAULT_GEN_TOKENS = 256;
/** One request: a training batch of 32 is not anyone's generation batch. */
export const DEFAULT_INFERENCE_BATCH = 1;

/** `--precision`: undefined when absent, null when unreadable. */
export function readInferencePrecision(v: unknown): InferencePrecision | undefined | null {
  if (v == null || v === '') return undefined;
  const s = String(v).toLowerCase().trim();
  return (INFERENCE_PRECISIONS as readonly string[]).includes(s) ? (s as InferencePrecision) : null;
}

/** What it does not count, printed with every inference peak. */
export const INFERENCE_NOT_COUNTED = [
  'the prefill working set (one layer\'s activations and attention at the prompt length) and the logits over the prompt',
  'the CUDA context and any framework reserve (vLLM, for one, preallocates a fixed share of the card for its cache)',
  'a second model, vision tower or tokenizer-side buffers loaded beside this one',
];

export interface InferencePeak {
  precision: InferencePrecision;
  batch: number;
  promptTokens: number;
  genTokens: number;
  weightsGb: number;
  /** KV bytes per token over every layer, at the cache precision. */
  kvBytesPerToken: number;
  /** KV cache of one sequence at prompt + generated tokens, GB. */
  kvPerSequenceGb: number;
  kvGb: number;
  /** Fixed recurrent state of one sequence (SSM / DeltaNet layers), bytes. 0 without such layers. */
  stateBytesPerSequence: number;
  /** Recurrent state for the whole batch, GB. */
  stateGb: number;
  /** weights + KV cache + recurrent state, GB, before headroom. */
  peakGb: number;
  headroom: number;
  fits: Array<{ gpu: string; gb: number; fits: boolean }>;
  smallestFitGpu: string | null;
  notCounted: string[];
}

export function inferencePeakFor(
  model: ModelArchitecture,
  opts: { batch?: number; promptTokens: number; genTokens?: number; precision?: InferencePrecision },
): InferencePeak | null {
  const precision = opts.precision ?? DEFAULT_INFERENCE_PRECISION;
  const batch = Math.max(1, Math.floor(opts.batch ?? DEFAULT_INFERENCE_BATCH));
  const promptTokens = Math.max(1, Math.floor(opts.promptTokens));
  const genTokens = Math.max(0, Math.floor(opts.genTokens ?? DEFAULT_GEN_TOKENS));
  const bytes = computeQuantPreview(model).totalBytes[(precision === 'bf16' ? 'fp16' : precision) as Precision];
  if (!(bytes > 0)) return null;
  // The cache is held at the compute dtype: fp32 for an fp32 run, 16-bit
  // otherwise (int8 / int4 weights still compute and cache in 16 bits).
  const kvValueBytes = precision === 'fp32' ? 4 : 2;
  const tokens = promptTokens + genTokens;
  const kvBytesPerToken = kvBytesPerTokenForModel(model, kvValueBytes, tokens);
  const kvPerSequenceGb = (kvBytesPerToken * tokens) / 1e9;
  const weightsGb = bytes / 1e9;
  const kvGb = kvPerSequenceGb * batch;
  const stateBytesPerSequence = recurrentStateBytesForModel(model, kvValueBytes);
  const stateGb = (stateBytesPerSequence * batch) / 1e9;
  const peakGb = weightsGb + kvGb + stateGb;
  const fits = PREFLIGHT_GPUS.map(g => ({ gpu: g.name, gb: g.gb, fits: peakGb * FIT_HEADROOM <= g.gb }));
  const smallest = [...fits].filter(f => f.fits).sort((a, b) => a.gb - b.gb)[0];
  return {
    precision, batch, promptTokens, genTokens,
    weightsGb, kvBytesPerToken, kvPerSequenceGb, kvGb, stateBytesPerSequence, stateGb, peakGb,
    headroom: FIT_HEADROOM,
    fits,
    smallestFitGpu: smallest?.gpu ?? null,
    notCounted: INFERENCE_NOT_COUNTED,
  };
}
