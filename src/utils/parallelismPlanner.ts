/**
 * parallelismPlanner — the scaling-book ch. 5 decision procedure as a pure
 * function. Given a model, a GPU type, a chip count, and a global token batch,
 * pick the DP / FSDP / TP mix and predict per-GPU memory and rough MFU.
 *
 * The rules (all roofline-derived, see the book):
 *  - DP/FSDP stay compute-bound while tokens-per-GPU ≳ C/W_link
 *    (H100 + 450 GB/s NVLink ≈ 2.2k; MoE inflates the floor by E/k).
 *  - TP stays compute-bound up to ≈ ffDim × W/C ways, and past a node (8)
 *    the cross-node link makes it strictly worse, so 8 is the hard cap.
 *  - Mixing FSDP with TP drops the per-GPU token floor to ≈ (C/W)² / (2·ffDim)
 *    (weight-gathering and activation-gathering costs balance).
 */
import { gpuById, type GpuHardware } from './hardwareSpecs';

export interface ParallelismPlanInputs {
  gpu: GpuHardware;
  numGpus: number;
  /** Global batch per optimizer step, in tokens (batchSize × seqLen). */
  batchTokens: number;
  paramCount: number;
  /** Feed-forward dim (drives the TP ceiling). 0 = unknown → assume 4096. */
  ffDim: number;
  /** Training-state bytes per param (bf16 weights + fp32 grads/Adam ≈ 18). */
  stateBytesPerParam?: number;
  /** MoE sparsity inflation E/k for the DP token floor. Default 1 (dense). */
  moeInflation?: number;
}

export interface ParallelismPlan {
  /** Data-parallel ways (FSDP shards along this axis when usesFsdp). */
  dp: number;
  /** Tensor-parallel ways (1 = none). */
  tp: number;
  usesFsdp: boolean;
  fitsSingleGpu: boolean;
  /** Tokens each DP shard processes per step. */
  tokensPerGpu: number;
  /** Compute-bound floor for this mix (already MoE-inflated). */
  minTokensPerGpu: number;
  /** TP ways beyond which the AllReduces dominate on this link. */
  tpMaxWays: number;
  /** Params + grads + optimizer per GPU after sharding. */
  perGpuStateBytes: number;
  commBound: boolean;
  /** Rough MFU anchor: ~0.40 when compute-bound, degraded when not. */
  expectedMFU: number;
  notes: string[];
}

/** GPUs one NVLink domain holds; TP past this crosses the slower node fabric. */
export const NODE_SIZE = 8;
/** The planner's MFU anchor when compute-bound (scaling-book order of magnitude, not a measurement). */
export const COMPUTE_BOUND_MFU = 0.40;

/**
 * The TP ways past which the per-layer AllReduces dominate on this GPU's link:
 * about ffDim x W / C, never above one node. One rule, shared by the planner
 * and `parallelLayout.ts`, so the two cannot disagree about where TP stops
 * paying.
 */
export function tpCeilingFor(gpu: GpuHardware, ffDim: number): number {
  const c = gpu.bf16TFLOPS * 1e12;
  const linkGBs = gpu.nvlinkGBs > 0 ? gpu.nvlinkGBs : 32; // PCIe fallback
  const cw = c / (linkGBs * 1e9);
  return Math.max(1, Math.min(NODE_SIZE, Math.floor((ffDim > 0 ? ffDim : 4096) / cw)));
}

export function planParallelism(inp: ParallelismPlanInputs): ParallelismPlan {
  const notes: string[] = [];
  const n = Math.max(1, Math.floor(inp.numGpus));
  const ffDim = inp.ffDim > 0 ? inp.ffDim : 4096;
  const stateBytes = inp.paramCount * (inp.stateBytesPerParam ?? 18);
  const usableBytes = inp.gpu.memoryGB * 1024 ** 3 * 0.85;
  const inflation = Math.max(1, inp.moeInflation ?? 1);

  const c = inp.gpu.bf16TFLOPS * 1e12;
  const linkGBs = inp.gpu.nvlinkGBs > 0 ? inp.gpu.nvlinkGBs : 32; // PCIe fallback
  const w = linkGBs * 1e9;
  const cw = c / w; // FLOPs per byte the link must amortize

  // Floors: pure DP/FSDP vs the mixed FSDP+TP regime.
  const dpFloor = Math.ceil(cw * inflation);
  const mixedFloor = Math.ceil(((cw * cw) / (2 * ffDim)) * inflation);
  const tpMaxWays = tpCeilingFor(inp.gpu, ffDim);

  const fitsSingleGpu = stateBytes * 1.3 <= usableBytes;
  // FSDP whenever the optimizer state doesn't fit replicated (the book's
  // step 2); it costs the same collectives as DP at these sizes.
  const usesFsdp = !fitsSingleGpu && n > 1;

  if (n === 1) {
    const perGpuStateBytes = stateBytes;
    if (!fitsSingleGpu) notes.push('Does not fit one GPU: raise the GPU count so FSDP can shard the optimizer state.');
    return {
      dp: 1, tp: 1, usesFsdp: false, fitsSingleGpu,
      tokensPerGpu: inp.batchTokens, minTokensPerGpu: dpFloor, tpMaxWays,
      perGpuStateBytes, commBound: false, expectedMFU: COMPUTE_BOUND_MFU, notes,
    };
  }

  // Step 1/2: pure DP (or FSDP) if the per-GPU token share clears the floor.
  const pureTokens = inp.batchTokens / n;
  if (pureTokens >= dpFloor) {
    notes.push(usesFsdp
      ? 'FSDP shards params, grads and optimizer state across all GPUs; batch is large enough to stay compute-bound.'
      : 'Model replicates on every GPU; plain data parallelism is enough.');
    return {
      dp: n, tp: 1, usesFsdp, fitsSingleGpu,
      tokensPerGpu: pureTokens, minTokensPerGpu: dpFloor, tpMaxWays,
      perGpuStateBytes: usesFsdp ? stateBytes / n : stateBytes,
      commBound: false, expectedMFU: COMPUTE_BOUND_MFU, notes,
    };
  }

  // Step 3: add TP inside the node until the (mixed) floor is met.
  let tp = 1;
  for (const candidate of [2, 4, 8]) {
    if (candidate > tpMaxWays || candidate > n) break;
    tp = candidate;
    const dp = Math.max(1, Math.floor(n / tp));
    if (inp.batchTokens / dp >= mixedFloor) break;
  }
  const dp = Math.max(1, Math.floor(n / tp));
  const tokensPerGpu = inp.batchTokens / dp;
  const floor = tp > 1 ? mixedFloor : dpFloor;
  const commBound = tokensPerGpu < floor;

  if (tp > 1) {
    notes.push(`TP ${tp}-way inside the node (ceiling ~${tpMaxWays} on this link) raises the per-GPU token share to ${Math.round(tokensPerGpu).toLocaleString()}.`);
  }
  if (tp > 1 && n % tp !== 0) {
    notes.push(`${n - dp * tp} GPU${n - dp * tp !== 1 ? 's' : ''} sit idle at this mix (${n} is not divisible by TP ${tp}); adjust the GPU count.`);
  }
  if (commBound) {
    notes.push('Still communication-bound at this batch: grow the global batch (or accept lower MFU).');
  }
  if (inflation > 1) {
    notes.push(`MoE sparsity inflates the token floor ${inflation}× (experts ÷ top-k).`);
  }

  // Sharding: FSDP divides state across every GPU; TP alone divides by tp.
  const perGpuStateBytes = usesFsdp ? stateBytes / n : stateBytes / tp;
  const expectedMFU = commBound
    ? Math.max(0.10, COMPUTE_BOUND_MFU * (tokensPerGpu / floor))
    : COMPUTE_BOUND_MFU;

  return {
    dp, tp, usesFsdp, fitsSingleGpu,
    tokensPerGpu, minTokensPerGpu: floor, tpMaxWays,
    perGpuStateBytes, commBound,
    expectedMFU: Math.round(expectedMFU * 100) / 100,
    notes,
  };
}

/** Convenience: plan for a Modal-style GPU id string; null if unknown GPU. */
export function planParallelismFor(
  gpuId: string,
  rest: Omit<ParallelismPlanInputs, 'gpu'>,
): ParallelismPlan | null {
  const gpu = gpuById(gpuId);
  return gpu ? planParallelism({ gpu, ...rest }) : null;
}
