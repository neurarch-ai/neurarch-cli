/**
 * hardwareSpecs — the single source of truth for accelerator physics.
 *
 * Every estimator in the app (costEstimator, llmAnalyzer, trainCost,
 * preflightReport, TransformerScaler, CostEstimator panel, modelCardExporter)
 * reads GPU numbers from here instead of carrying its own table. Before this
 * file existed the app had four divergent GPU tables (H100 was 989 TFLOPS in
 * one and 1979 in another — the latter is the sparsity number and never the
 * right one for dense model math).
 *
 * Conventions, following the roofline framing in jax-ml.github.io/scaling-book:
 *  - TFLOPS are DENSE tensor-core numbers, sparsity off. bf16 column falls
 *    back to the fp16 tensor rate on pre-Ampere parts.
 *  - An operation's arithmetic intensity is FLOPs / bytes moved. When it is
 *    below the machine balance (peak FLOPs ÷ memory bandwidth) the op is
 *    memory-bandwidth-bound and more FLOPs won't help.
 *  - Interconnect: `nvlinkGBs` is per-GPU egress over NVLink (0 = PCIe only);
 *    `nodeEgressGBs` is the node's egress to the cluster fabric.
 */

export interface GpuHardware {
  id: string;
  label: string;
  tier: 'datacenter' | 'consumer' | 'apple' | 'tpu';
  /** Total device memory in GB (unified memory for Apple parts). */
  memoryGB: number;
  /** Dense bf16 (or fp16 tensor-core) TFLOPS, sparsity off. */
  bf16TFLOPS: number;
  /** Dense fp32 TFLOPS (CUDA / shader cores). */
  fp32TFLOPS: number;
  /** HBM / memory bandwidth in GB/s. */
  memBandwidthGBs: number;
  /** Per-GPU NVLink egress bandwidth in GB/s. 0 = PCIe only (~32 GB/s usable). */
  nvlinkGBs: number;
  /** Node egress to the cluster fabric (InfiniBand / Ethernet) in GB/s. */
  nodeEgressGBs: number;
}

// memBandwidthGBs for the two cards the layout check's cost model was
// validated on (scripts/layout-calibration/), from NVIDIA's datasheets:
// L4 300 GB/s GDDR6 and 121 dense bf16 TFLOPS (242 is the sparsity figure),
// "NVIDIA L4 Tensor Core GPU" datasheet; H100 SXM 3.35 TB/s HBM3 and 989 dense
// bf16 TFLOPS, "NVIDIA H100 Tensor Core GPU" datasheet.
export const GPU_HARDWARE: GpuHardware[] = [
  { id: 'b200',     label: 'B200 (192 GB)',     tier: 'datacenter', memoryGB: 192, bf16TFLOPS: 2250, fp32TFLOPS: 80,   memBandwidthGBs: 8000, nvlinkGBs: 900, nodeEgressGBs: 800 },
  { id: 'h200',     label: 'H200 (141 GB)',     tier: 'datacenter', memoryGB: 141, bf16TFLOPS: 989,  fp32TFLOPS: 67,   memBandwidthGBs: 4800, nvlinkGBs: 450, nodeEgressGBs: 400 },
  { id: 'h100-sxm', label: 'H100 SXM (80 GB)',  tier: 'datacenter', memoryGB: 80,  bf16TFLOPS: 989,  fp32TFLOPS: 67,   memBandwidthGBs: 3350, nvlinkGBs: 450, nodeEgressGBs: 400 },
  { id: 'a100-80g', label: 'A100 (80 GB)',      tier: 'datacenter', memoryGB: 80,  bf16TFLOPS: 312,  fp32TFLOPS: 19.5, memBandwidthGBs: 2039, nvlinkGBs: 300, nodeEgressGBs: 200 },
  { id: 'a100-40g', label: 'A100 (40 GB)',      tier: 'datacenter', memoryGB: 40,  bf16TFLOPS: 312,  fp32TFLOPS: 19.5, memBandwidthGBs: 1555, nvlinkGBs: 300, nodeEgressGBs: 200 },
  { id: 'l40s',     label: 'L40S (48 GB)',      tier: 'datacenter', memoryGB: 48,  bf16TFLOPS: 181,  fp32TFLOPS: 91.6, memBandwidthGBs: 864,  nvlinkGBs: 0,   nodeEgressGBs: 0 },
  { id: 'l4',       label: 'L4 (24 GB)',        tier: 'datacenter', memoryGB: 24,  bf16TFLOPS: 121,  fp32TFLOPS: 30.3, memBandwidthGBs: 300,  nvlinkGBs: 0,   nodeEgressGBs: 0 },
  { id: 'a10g',     label: 'A10G (24 GB)',      tier: 'datacenter', memoryGB: 24,  bf16TFLOPS: 70,   fp32TFLOPS: 31.2, memBandwidthGBs: 600,  nvlinkGBs: 0,   nodeEgressGBs: 0 },
  { id: 't4',       label: 'T4 (16 GB)',        tier: 'datacenter', memoryGB: 16,  bf16TFLOPS: 65,   fp32TFLOPS: 8.1,  memBandwidthGBs: 320,  nvlinkGBs: 0,   nodeEgressGBs: 0 },
  { id: 'v100',     label: 'V100 (16 GB)',      tier: 'datacenter', memoryGB: 16,  bf16TFLOPS: 125,  fp32TFLOPS: 15.7, memBandwidthGBs: 900,  nvlinkGBs: 150, nodeEgressGBs: 100 },
  // Consumer bf16 numbers use fp32 accumulate (the training-relevant rate).
  { id: 'rtx-4090', label: 'RTX 4090 (24 GB)',  tier: 'consumer',   memoryGB: 24,  bf16TFLOPS: 82.6, fp32TFLOPS: 82.6, memBandwidthGBs: 1008, nvlinkGBs: 0,   nodeEgressGBs: 0 },
  { id: 'rtx-3090', label: 'RTX 3090 (24 GB)',  tier: 'consumer',   memoryGB: 24,  bf16TFLOPS: 71,   fp32TFLOPS: 35.6, memBandwidthGBs: 936,  nvlinkGBs: 0,   nodeEgressGBs: 0 },
  { id: 'm3-max',   label: 'M3 Max (128 GB)',   tier: 'apple',      memoryGB: 128, bf16TFLOPS: 14.2, fp32TFLOPS: 14.2, memBandwidthGBs: 400,  nvlinkGBs: 0,   nodeEgressGBs: 0 },
  { id: 'm3-pro',   label: 'M3 Pro (36 GB)',    tier: 'apple',      memoryGB: 36,  bf16TFLOPS: 6,    fp32TFLOPS: 6,    memBandwidthGBs: 150,  nvlinkGBs: 0,   nodeEgressGBs: 0 },
  // TPUs (scaling-book ch. 2 numbers). nvlinkGBs carries the per-chip ICI
  // egress; TPU pods route everything over ICI so nodeEgressGBs stays 0.
  // fp32TFLOPS mirrors bf16 because no consumer routes TPUs through an fp32
  // path (training panels filter the tier out); do not read it as MXU fp32.
  { id: 'tpu-v5e',  label: 'TPU v5e (16 GB)',   tier: 'tpu',        memoryGB: 16,  bf16TFLOPS: 197,  fp32TFLOPS: 197,  memBandwidthGBs: 819,  nvlinkGBs: 180, nodeEgressGBs: 0 },
  { id: 'tpu-v5p',  label: 'TPU v5p (96 GB)',   tier: 'tpu',        memoryGB: 96,  bf16TFLOPS: 459,  fp32TFLOPS: 459,  memBandwidthGBs: 2765, nvlinkGBs: 540, nodeEgressGBs: 0 },
  { id: 'tpu-v6e',  label: 'TPU v6e (32 GB)',   tier: 'tpu',        memoryGB: 32,  bf16TFLOPS: 918,  fp32TFLOPS: 918,  memBandwidthGBs: 1640, nvlinkGBs: 360, nodeEgressGBs: 0 },
];

const BY_ID = new Map(GPU_HARDWARE.map(g => [g.id, g]));

export function gpuById(id: string): GpuHardware | undefined {
  return BY_ID.get(id);
}

/** Modal GPU SKU → hardware id (the Train tab uses Modal's SKU names). */
export const MODAL_SKU_TO_GPU_ID: Record<string, string> = {
  'T4': 't4',
  'L4': 'l4',
  'A10G': 'a10g',
  'L40S': 'l40s',
  'A100-40GB': 'a100-40g',
  'A100-80GB': 'a100-80g',
  'H100': 'h100-sxm',
  'H200': 'h200',
};

export const PRECISION_BYTES: Record<string, number> = {
  fp32: 4,
  bf16: 2,
  fp16: 2,
  fp8: 1,
  int8: 1,
  int4: 0.5,
};

// ─────────────────────────────────────────────────────────────────────────────
// Roofline
// ─────────────────────────────────────────────────────────────────────────────

export type RooflineBound = 'compute' | 'memory';

export interface RooflineTime {
  seconds: number;
  computeSeconds: number;
  memorySeconds: number;
  boundBy: RooflineBound;
}

export interface RooflineOptions {
  /** Which FLOPs column to use. Default bf16 (mixed-precision training / fp16 inference). */
  precision?: 'bf16' | 'fp32';
  /** Fraction of peak FLOPs realistically achieved (MFU). Default 1 (theoretical). */
  computeUtilization?: number;
  /** Fraction of peak bandwidth realistically achieved. Default 1 (theoretical). */
  memoryUtilization?: number;
}

function peakFlopsPerSec(gpu: GpuHardware, precision: 'bf16' | 'fp32' = 'bf16'): number {
  return (precision === 'fp32' ? gpu.fp32TFLOPS : gpu.bf16TFLOPS) * 1e12;
}

/**
 * The classic roofline: an op taking `flops` FLOPs and moving `bytes` bytes
 * runs in max(compute time, memory time). Whichever side wins tells you what
 * to optimize — more FLOPs won't speed up a memory-bound op.
 */
export function rooflineTime(
  flops: number,
  bytes: number,
  gpu: GpuHardware,
  opts: RooflineOptions = {},
): RooflineTime {
  const c = peakFlopsPerSec(gpu, opts.precision) * (opts.computeUtilization ?? 1);
  const w = gpu.memBandwidthGBs * 1e9 * (opts.memoryUtilization ?? 1);
  const computeSeconds = c > 0 ? flops / c : 0;
  const memorySeconds = w > 0 ? bytes / w : 0;
  return {
    seconds: Math.max(computeSeconds, memorySeconds),
    computeSeconds,
    memorySeconds,
    boundBy: computeSeconds >= memorySeconds ? 'compute' : 'memory',
  };
}

/**
 * Machine balance: peak FLOPs ÷ memory bandwidth, in FLOPs per byte.
 * Ops whose arithmetic intensity is below this are memory-bound on this GPU.
 * H100 bf16 ≈ 295; A100 ≈ 153.
 */
export function machineBalance(gpu: GpuHardware, precision: 'bf16' | 'fp32' = 'bf16'): number {
  const w = gpu.memBandwidthGBs * 1e9;
  return w > 0 ? peakFlopsPerSec(gpu, precision) / w : 0;
}

/**
 * Critical batch size for a weight-streaming matmul: the token batch below
 * which the matmul is memory-bound (dominated by reading the weights). A
 * [B,D]×[D,F] matmul does 2BDF FLOPs over D·F·bytesPerParam weight bytes, so
 * intensity ≈ 2B/bytesPerParam; setting that equal to the machine balance:
 *   B_crit = machineBalance × bytesPerParam / 2
 * bf16 on H100 ≈ 295 tokens; int8 weights halve it.
 */
export function criticalBatchSize(gpu: GpuHardware, bytesPerParam = 2): number {
  return Math.round((machineBalance(gpu) * bytesPerParam) / 2);
}

// ─────────────────────────────────────────────────────────────────────────────
// KV cache — the one canonical formula
// ─────────────────────────────────────────────────────────────────────────────

export interface KvCacheSpec {
  numLayers: number;
  bytesPerValue: number;
  /** KV heads (GQA: < query heads; MQA: 1; MHA: = query heads). */
  kvHeads?: number;
  headDim?: number;
  /**
   * Multi-head Latent Attention (DeepSeek): instead of K/V per head, cache a
   * single low-rank latent per token (plus a small decoupled-RoPE key slice)
   * and up-project at attention time. Setting this switches the formula.
   */
  mlaLatentDim?: number;
  /** Decoupled RoPE key dim cached alongside the MLA latent (DeepSeek: 64). */
  mlaRopeDim?: number;
}

/**
 * KV cache bytes per token across all layers.
 *  - MHA/GQA: 2 (K+V) × kvHeads × headDim × bytes × layers
 *  - MLA:     (latentDim + ropeDim) × bytes × layers — one latent, not 2×,
 *             because K and V are both reconstructed from the same latent.
 */
export function kvCachePerTokenBytes(spec: KvCacheSpec): number {
  const L = Math.max(0, spec.numLayers);
  if (spec.mlaLatentDim && spec.mlaLatentDim > 0) {
    return (spec.mlaLatentDim + (spec.mlaRopeDim ?? 0)) * spec.bytesPerValue * L;
  }
  const kvHeads = spec.kvHeads ?? 0;
  const headDim = spec.headDim ?? 0;
  return 2 * kvHeads * headDim * spec.bytesPerValue * L;
}

// ─────────────────────────────────────────────────────────────────────────────
// Decode / prefill step model (scaling-book ch. 7)
// ─────────────────────────────────────────────────────────────────────────────

export interface DecodeEstimateInputs {
  gpu: GpuHardware;
  /** Concurrent sequences generating together. */
  batchSize: number;
  /** Model weight bytes at serving precision. */
  weightBytes: number;
  /** KV cache bytes for ONE request at the current context length. */
  kvBytesPerRequest: number;
  /** Forward FLOPs per generated token (≈ 2 × params for dense models). */
  flopsPerToken: number;
  /** MFU-style compute utilization for the MLP side. Default 0.6. */
  computeUtilization?: number;
  /** Achievable fraction of peak HBM bandwidth. Default 0.8. */
  memoryUtilization?: number;
}

export interface DecodeEstimate {
  /** Seconds per decode step (all sequences advance one token). */
  stepSeconds: number;
  /** Aggregate throughput: batch ÷ stepSeconds. */
  tokensPerSecond: number;
  /** Per-request generation speed: 1 ÷ stepSeconds. */
  perRequestTokensPerSecond: number;
  boundBy: RooflineBound;
  /** Batch size above which the MLP side goes compute-bound on this GPU. */
  criticalBatchSize: number;
}

/**
 * Autoregressive decode step time. Two terms, per the scaling book:
 *  - attention: streams the batch's KV cache every step — always memory-bound
 *  - MLP/projections: streams the weights; compute-bound only past B_crit
 *   stepTime = B·kvBytes/W + max(B·flopsPerToken/C, weightBytes/W)
 * This is why decode throughput is a bandwidth question, not a TFLOPS one.
 */
export function decodeStepEstimate(inp: DecodeEstimateInputs): DecodeEstimate {
  const w = inp.gpu.memBandwidthGBs * 1e9 * (inp.memoryUtilization ?? 0.8);
  const c = peakFlopsPerSec(inp.gpu) * (inp.computeUtilization ?? 0.6);
  const B = Math.max(1, inp.batchSize);
  if (w <= 0 || c <= 0) {
    return { stepSeconds: 0, tokensPerSecond: 0, perRequestTokensPerSecond: 0, boundBy: 'memory', criticalBatchSize: 0 };
  }
  const attnSeconds = (B * inp.kvBytesPerRequest) / w;
  const mlpCompute = (B * inp.flopsPerToken) / c;
  const mlpMemory = inp.weightBytes / w;
  const stepSeconds = attnSeconds + Math.max(mlpCompute, mlpMemory);
  return {
    stepSeconds,
    tokensPerSecond: stepSeconds > 0 ? B / stepSeconds : 0,
    perRequestTokensPerSecond: stepSeconds > 0 ? 1 / stepSeconds : 0,
    boundBy: mlpCompute >= mlpMemory ? 'compute' : 'memory',
    criticalBatchSize: criticalBatchSize(inp.gpu),
  };
}

/**
 * Prefill is one big batched matmul over the prompt — compute-bound for any
 * realistic prompt length, so a plain FLOPs ÷ compute estimate is honest.
 */
export function prefillSeconds(
  promptTokens: number,
  flopsPerToken: number,
  gpu: GpuHardware,
  computeUtilization = 0.6,
): number {
  const c = peakFlopsPerSec(gpu) * computeUtilization;
  return c > 0 ? (promptTokens * flopsPerToken) / c : 0;
}
