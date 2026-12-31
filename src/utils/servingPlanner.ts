/**
 * servingPlanner — prefill/decode capacity math (scaling-book ch. 8).
 *
 * Prefill is one big compute-bound matmul; decode is a memory-bound token
 * loop. Saturating a fleet therefore needs MORE prefill capacity than decode
 * capacity whenever prompts are long (the book's LLaMA example lands at ~3
 * prefill servers per generation server). This module sizes both sides for a
 * target QPS and prices the result per million generated tokens.
 */
import { decodeStepEstimate, prefillSeconds, type GpuHardware, type RooflineBound } from './hardwareSpecs';

export interface ServingPlanInputs {
  gpu: GpuHardware;
  /** Model weight bytes at serving precision. */
  weightBytes: number;
  /** KV cache bytes per token (all layers). */
  kvBytesPerToken: number;
  /**
   * Fixed recurrent state per request, bytes (Mamba / DeltaNet layers;
   * `recurrentStateBytesForModel`). Held once per sequence whatever the
   * context, so it is added to each request's cache rather than scaled by it.
   * Omitted = 0, which is exact for an attention-only model.
   */
  stateBytesPerRequest?: number;
  /** Forward FLOPs per token (2 × activated params for MoE). */
  flopsPerToken: number;
  /** Average prompt length in tokens. */
  promptTokens: number;
  /** Average generated tokens per request. */
  genTokens: number;
  /** Concurrent requests per decode replica (continuous batching). */
  batchSize: number;
  /** Optional fleet target in requests/second. */
  targetQps?: number;
  /** Optional $/GPU-hour to price tokens. */
  hourlyUsd?: number;
}

export interface ServingPlan {
  /** Seconds of compute to prefill one request's prompt. */
  prefillSecondsPerRequest: number;
  /** Decode step seconds at the configured batch (mid-generation context). */
  decodeStepSeconds: number;
  /** Seconds to generate genTokens for one request. */
  decodeSecondsPerRequest: number;
  /** Steady-state requests/sec one decode replica sustains. */
  decodeQpsPerReplica: number;
  /** Requests/sec one prefill GPU sustains. */
  prefillQpsPerGpu: number;
  /** Prefill GPUs needed per decode replica to keep it fed. */
  prefillToDecodeRatio: number;
  /** Whether weights + the batch's KV fit one GPU (decode replica = 1 GPU). */
  fits: boolean;
  boundBy: RooflineBound;
  /** Fleet sizing when targetQps given. */
  fleet?: { prefillGpus: number; decodeGpus: number; totalGpus: number };
  /** $ per million GENERATED tokens (decode + amortized prefill share). */
  costPerMTokens?: number;
}

export function planServing(inp: ServingPlanInputs): ServingPlan {
  const batch = Math.max(1, inp.batchSize);
  // Mid-generation context: the prompt plus half the completion.
  const avgContext = Math.max(1, inp.promptTokens + inp.genTokens / 2);
  const kvPerRequest = inp.kvBytesPerToken * avgContext + Math.max(0, inp.stateBytesPerRequest ?? 0);

  const prefillSec = prefillSeconds(inp.promptTokens, inp.flopsPerToken, inp.gpu);
  const est = decodeStepEstimate({
    gpu: inp.gpu,
    batchSize: batch,
    weightBytes: inp.weightBytes,
    kvBytesPerRequest: kvPerRequest,
    flopsPerToken: inp.flopsPerToken,
  });
  const decodePerReq = inp.genTokens * est.stepSeconds;
  const decodeQps = decodePerReq > 0 ? batch / decodePerReq : 0;
  const prefillQps = prefillSec > 0 ? 1 / prefillSec : 0;
  const ratio = prefillQps > 0 ? decodeQps / prefillQps : 0;

  const usable = inp.gpu.memoryGB * 1e9 * 0.9;
  const fits = inp.weightBytes + kvPerRequest * batch <= usable;

  let fleet: ServingPlan['fleet'];
  if (inp.targetQps && inp.targetQps > 0 && decodeQps > 0 && prefillQps > 0) {
    const decodeGpus = Math.ceil(inp.targetQps / decodeQps);
    const prefillGpus = Math.ceil(inp.targetQps / prefillQps);
    fleet = { prefillGpus, decodeGpus, totalGpus: prefillGpus + decodeGpus };
  }

  let costPerMTokens: number | undefined;
  if (inp.hourlyUsd && inp.hourlyUsd > 0 && est.tokensPerSecond > 0) {
    // One decode replica plus its prefill share, priced against the tokens
    // the decode side emits.
    const gpusPerUnit = 1 + ratio;
    const dollarsPerSec = (inp.hourlyUsd * gpusPerUnit) / 3600;
    costPerMTokens = (dollarsPerSec / est.tokensPerSecond) * 1e6;
  }

  return {
    prefillSecondsPerRequest: prefillSec,
    decodeStepSeconds: est.stepSeconds,
    decodeSecondsPerRequest: decodePerReq,
    decodeQpsPerReplica: decodeQps,
    prefillQpsPerGpu: prefillQps,
    prefillToDecodeRatio: ratio,
    fits,
    boundBy: est.boundBy,
    fleet,
    costPerMTokens,
  };
}
