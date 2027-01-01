/**
 * serveConfigCheck: will this vLLM / SGLang / llama.cpp launch start, does it
 * hold what it was asked to hold, and is it serving the model the way the
 * model was published? Answered from the config, the launch command and the
 * card, before anything is loaded.
 *
 * Why this exists (public evidence):
 *   - Mining 66,584 public GitHub issues across 17 training, fine-tuning and
 *     serving repos (2024-01 to 2026-10), the serving trackers (vLLM, SGLang,
 *     TGI, Ollama, llama.cpp) grew 1.58x per month, and inside them the
 *     config-arithmetic classes grew fastest: tensor / pipeline / expert
 *     parallel config 3.96x, quantization / dtype 2.43x, max length and KV
 *     cache 2.41x. All three are decidable from model config + engine flags +
 *     card. Classifier precision on a hand-checked sample was 93% for the
 *     parallel class and 53% for max length / KV, so the levels carry error;
 *     the trend is the claim.
 *   - "A First Look at Bugs in LLM Inference Engines" (Liu et al., arXiv
 *     2506.09713, ACM TOSEM): configuration is the root cause of 23% of 929
 *     bugs in llama.cpp, vLLM, DeepSpeed, MLC-LLM and TensorRT-LLM.
 *   - Serving configuration silently changes quality: gpt-oss-120b scored
 *     0.400 on vllm-mlx against 0.650 on Ollama with the same weights, because
 *     the Jinja chat template bundled in tokenizer_config.json diverges from
 *     the harmony training format (github.com/waybarrios/vllm-mlx/issues/568);
 *     Moonshot ships a vendor verifier for Kimi K2 because third-party hosts
 *     mis-set sampler parameters, templates and tool-call schemas
 *     (github.com/MoonshotAI/K2-Vendor-Verifier); Anthropic's September 2025
 *     postmortem traces two of three incidents to serving configuration
 *     (anthropic.com/engineering/a-postmortem-of-three-recent-issues).
 *
 * What it checks, in six groups (`area` on each finding):
 *   1. parallel  TP divides attention heads; KV heads (replicated past TP);
 *                per-rank FFN / expert width and a block-quantized checkpoint's
 *                block size; TP x PP x DP vs GPU count; expert parallel vs the
 *                expert count.
 *   2. context   served length vs the engine's derived maximum
 *                (max_position_embeddings with rope_scaling), learned positions.
 *   3. memory    the engine's own arithmetic, ported: vLLM's KV cache spec per
 *                attention type (full, sliding window, chunked local, MLA,
 *                Mamba state, cross attention), its hybrid grouping and
 *                blocks, and the reserve it takes before the KV cache (weights,
 *                activation peak, non-torch, CUDA graphs from v0.20), version
 *                gated; SGLang's own mem_fraction_static formula and tier
 *                defaults; llama.cpp's cells, including its sliding-window
 *                cache size and the GGUF header's real tensor bytes. Predicts
 *                the "GPU KV cache size" and "Maximum concurrency" lines.
 *   4. quant     dtype and quant method vs the card, from per-engine tables
 *                generated from each release's own get_min_capability()
 *                (scripts/gen-serve-engine-tables.mjs); vLLM recipes
 *                (parsers, trust-remote-code, min_vllm_version).
 *   5. template  chat template present or overridden, a short cited list of
 *                known reference mismatches, sampler defaults vs
 *                generation_config.json, pad == eos, BOS duplication, tool and
 *                reasoning parser flags.
 *   6. change    with `against`: which config keys changed and what that does
 *                to memory, context and the template.
 *
 * Every number is predicted from the config, not measured. What an engine
 * computes is reproduced; what it measures at startup (vLLM's activation peak,
 * NCCL buffers, CUDA graph pool) is estimated and labelled. Template checks
 * read files and render four fixed conversations (templatePortability.ts) to
 * find calls the template never defines; "no template finding" does not prove
 * two stacks produce the same prompt.
 *
 * Pure: no network, no store. Same report shape as `configDataFit.ts` and
 * `parallelLayout.ts`: `checked`, `skipped` (with the reason) and `findings`,
 * so "no findings" is never read as "all checked". The GPU resolver and the
 * head / KV-head / FFN / expert geometry are `parallelLayout.ts`'s.
 */
import { checkTemplatePortability, specialTokenText } from './templatePortability';
import type { MLComponent, ModelArchitecture } from '../types';
import { inferencePeakFor } from './inferenceMemory';
import { estimateLayerParams } from './paramEstimator';
import { geometryOf, resolveLayoutGpu } from './parallelLayout';
import type { GpuHardware } from './hardwareSpecs';
import { ENGINE_QUANT_TABLES, VLLM_RECIPES, type EngineQuantTable, type RecipeEntry } from './serveEngineTables.generated';
import { splitEnvPrefix, launchEnvEffects, visibleGpus, type LaunchEnvEffect } from './serveEnv';
import { quantGroupingOf, quantSplitsOf, certainSplits, excludesTouching, kindOf, splitBreaks, perRank, type QuantSplit } from './quantGroupSplit';

// ── Types ────────────────────────────────────────────────────────────────────

export type ServeEngine = 'vllm' | 'sglang' | 'llamacpp';
export const SERVE_ENGINES: readonly ServeEngine[] = ['vllm', 'sglang', 'llamacpp'];

/** Engine arguments, normalised across the three engines. Absent = not given. */
export interface ServeArgs {
  model?: string;
  tp?: number;
  pp?: number;
  dp?: number;
  /** vLLM `--enable-expert-parallel` (EP = TP x DP), SGLang `--ep-size N`. */
  expertParallel?: boolean;
  epSize?: number;
  /** vLLM --max-model-len, SGLang --context-length. */
  maxModelLen?: number;
  /** vLLM --max-num-seqs, SGLang --max-running-requests. */
  maxNumSeqs?: number;
  /** vLLM --gpu-memory-utilization. */
  gpuMemoryUtilization?: number;
  /** SGLang --mem-fraction-static. */
  memFractionStatic?: number;
  dtype?: string;
  quantization?: string;
  kvCacheDtype?: string;
  /** --rope-scaling, or rope_scaling inside --hf-overrides / --json-model-override-args. */
  ropeScaling?: Record<string, unknown>;
  /** max_position_embeddings inside --hf-overrides. */
  maxPositionOverride?: number;
  chatTemplate?: string;
  toolCallParser?: string;
  enableAutoToolChoice?: boolean;
  reasoningParser?: string;
  /** vLLM --generation-config ('auto' | 'vllm' | a folder); SGLang --sampling-defaults. */
  generationConfigMode?: string;
  /** vLLM --override-generation-config JSON, llama.cpp --temp / --top-p / ... */
  samplerFlags?: SamplerSettings;
  /** vLLM --default-chat-template-kwargs JSON: e.g. enable_thinking, which decides the mode every request gets. */
  chatTemplateKwargs?: Record<string, unknown>;
  /** llama.cpp */
  ctxSize?: number;
  nGpuLayers?: number | 'all' | 'auto';
  nParallel?: number;
  kvUnified?: boolean;
  cacheTypeK?: string;
  cacheTypeV?: string;
  /** llama.cpp --rope-scaling {none,linear,yarn}, --rope-scale N, --yarn-orig-ctx N. */
  ropeScalingType?: string;
  ropeScale?: number;
  yarnOrigCtx?: number;
  /** The GGUF file name (or -hf repo:quant), for the quant type. */
  ggufFile?: string;
  /** vLLM --max-num-batched-tokens (the profile run's token count, and the in-flight window of sliding layers). */
  maxNumBatchedTokens?: number;
  /** vLLM --enforce-eager / SGLang --disable-cuda-graph: no CUDA graph memory. */
  enforceEager?: boolean;
  /** vLLM --block-size. */
  blockSize?: number;
  /** vLLM --revision / --code-revision / --tokenizer-revision: the Hub revisions the operator pinned, by flag. */
  revisionPins?: { revision?: string; codeRevision?: string; tokenizerRevision?: string };
  /** vLLM --kv-cache-memory-bytes: the KV cache per GPU, in place of what --gpu-memory-utilization leaves. */
  kvCacheMemoryBytes?: number;
  /** vLLM --limit-mm-per-prompt, per modality (0 turns a tower off and skips its profiling). */
  limitMmPerPrompt?: Record<string, number>;
  /** vLLM --mm-processor-kwargs (max_pixels, do_pan_and_scan, ...). */
  mmProcessorKwargs?: Record<string, unknown>;
  /** vLLM --skip-mm-profiling. */
  skipMmProfiling?: boolean;
  /** vLLM --mm-encoder-tp-mode: 'data' runs the vision tower data-parallel, so its heads are not split across TP ranks. */
  mmEncoderTpMode?: string;
  /** vLLM -cc / --compilation-config: the CUDA graph fields it reads. */
  cudagraphCaptureSizes?: number[];
  maxCudagraphCaptureSize?: number;
  cudagraphMode?: string;
  /** vLLM --speculative-config num_speculative_tokens: decode query length is 1 + this. */
  numSpeculativeTokens?: number;
  /** SGLang --chunked-prefill-size. */
  chunkedPrefillSize?: number;
  /** SGLang --enable-dp-attention (with --dp-size). */
  dpAttention?: boolean;
  /** SGLang --moe-a2a-backend deepep. */
  deepep?: boolean;
  /** llama.cpp -ub / --ubatch-size. */
  nUbatch?: number;
  /** llama.cpp --swa-full. */
  swaFull?: boolean;
  /** Every flag name on the command line, read or not (for recipe base args). */
  flags?: string[];
  /** Environment assignments on the launch line or exported before it (`VLLM_USE_V1=0 vllm serve ...`). See serveEnv.ts. */
  env?: Record<string, string>;
}

export interface SamplerSettings {
  temperature?: number;
  top_p?: number;
  top_k?: number;
  repetition_penalty?: number;
  presence_penalty?: number;
}

export interface ParsedServeCommand {
  engine: ServeEngine | null;
  args: ServeArgs;
  /** Flags this parser does not read, kept so a reader can see what was not checked. */
  ignored: string[];
}

export interface ServeModelSide {
  model: ModelArchitecture;
  /** Hugging Face config.json, raw. */
  config?: Record<string, unknown> | null;
  /** tokenizer_config.json. */
  tokenizerConfig?: Record<string, unknown> | null;
  /** chat_template.jinja, when the repo ships the template as its own file. */
  chatTemplateFile?: string | null;
  /** generation_config.json. */
  generationConfig?: Record<string, unknown> | null;
  /** Model id, for the known-issue list. */
  modelId?: string;
  /** What the checkpoint's own files say its weights weigh (safetensors index / Hub API), when readable. */
  publishedWeights?: PublishedWeights | null;
}

/**
 * The checkpoint's stored size, independent of how we read the config:
 * `model.safetensors.index.json` metadata.total_size (bytes of every tensor in
 * the repo), and the Hub API's per-dtype element counts where it gives them.
 */
export interface PublishedWeights {
  /** Bytes of every stored tensor. */
  totalBytes: number;
  /** Where the figure was read. */
  source: string;
  /** Hub API `safetensors.parameters`: element count per stored dtype (F32, BF16, F8_E4M3, U8, ...). */
  dtypeParams?: Record<string, number> | null;
  /** Index metadata `save_format` (e.g. "mxfp4"), when the repo states one. */
  saveFormat?: string | null;
}

export interface ServeInput extends ServeModelSide {
  engine: ServeEngine;
  args: ServeArgs;
  /** Card id or unambiguous prefix (h100, a100-80g, l4, ...). */
  gpu?: string;
  /** GPUs the server is launched on. Default: TP x PP x DP. */
  gpus?: number;
  /** What clients send (or a gateway forces), on top of the engine defaults. */
  sampler?: SamplerSettings;
  /** The model this deployment is replacing, for the change diff. */
  against?: ServeModelSide;
  /** Engine release (`0.19.1`), for version-gated defaults and tables. Default: the newest release the tables were read from. */
  engineVersion?: string;
  /** llama.cpp: the GGUF header, read from the file itself (see scripts/ggufHeader.ts). */
  gguf?: GgufSummary | null;
  /** --gpu-mem: the card's total memory in GiB (as torch reports it), replacing the table's figure or making a custom card. */
  gpuMemGiB?: number;
  /** --gpu-mem-used: GiB already taken on each GPU by other processes before the engine starts. */
  gpuMemUsedGiB?: number;
}

/** What a GGUF header says about the weights and the cache, read without loading tensors. */
export interface GgufSummary {
  source: string;
  arch: string;
  fileType: string | null;
  tensorBytes: number;
  tensorCount: number;
  /** Tensor type holding the most bytes (Q4_K, Q6_K, ...). */
  dominantType: string | null;
  blockCount: number | null;
  contextLength: number | null;
  headCount: number | null;
  /** Per-layer KV head counts when the header stores an array. */
  headCountKv: number | number[] | null;
  keyLength: number | null;
  valueLength: number | null;
  embeddingLength: number | null;
  slidingWindow: number | null;
  kvLoraRank: number | null;
  ropeDim: number | null;
}

export type ServeArea = 'parallel' | 'context' | 'memory' | 'quant' | 'template' | 'sampler' | 'change';

export interface ServeFinding {
  rule: string;
  area: ServeArea;
  severity: 'block' | 'warn' | 'info';
  title: string;
  detail: string;
  fix: string;
  /** Where the rule's fact comes from, when it is not arithmetic over the config. */
  source?: string;
}

export interface ServeMemory {
  /** Bytes per parameter the weights were sized at, as a sentence. */
  weightsBasis: string;
  weightsGbTotal: number;
  weightsGbPerGpu: number;
  /** Card memory x the engine's fraction, per GPU. */
  budgetGbPerGpu: number;
  /** KV bytes per token held on ONE GPU, at the cache dtype. */
  kvBytesPerTokenPerGpu: number;
  /** Fixed recurrent state of one sequence on one GPU (SSM / DeltaNet layers). */
  stateBytesPerSequencePerGpu: number;
  /** KV for ONE full-length sequence on one GPU. */
  kvGbPerSequencePerGpu: number;
  /** Budget left for KV after the weights; an upper bound (engine reserve not counted). */
  kvCapacityGbPerGpu: number;
  /** Tokens of KV that fit, upper bound. */
  tokenCapacity: number;
  /** Concurrent sequences at the full served length that fit. */
  maxConcurrentFullLength: number;
  notCounted: string[];
  /**
   * How the numbers were made: `engine` when the engine's own arithmetic was
   * reproduced from the config (vLLM's KV groups and reserve, SGLang's fraction,
   * llama.cpp's cells); `upper-bound` when only the graph was available and the
   * engine reserve is left out.
   */
  method: 'engine' | 'upper-bound';
  /** The card total the engine multiplies its fraction by, GiB, and where that figure comes from. */
  cardTotalGib?: number;
  cardTotalSource?: string;
  /** vLLM: what comes out of total x utilization before the KV cache (GiB). SGLang: the reserve its own default leaves. */
  reserve?: ReserveTerm[];
  /** SGLang: the fraction SGLang would choose itself, and the reserve behind it. */
  sglangDefault?: { memFractionStatic: number; reservedMb: number; chunkedPrefill: number; decodeMaxBs: number; terms: Array<{ what: string; mb: number }> };
  /** vLLM: the pool as kv_cache_planning builds it. */
  pool?: { blockSize: number; numBlocks: number; groups: Array<{ kind: string; layers: number; blocksPerRequest: number }>; printedTokens: number };
  /** One sentence per decision taken reading the config (sliding layers, MLA, replication...). */
  layoutNotes?: string[];
}

export interface ServeChange {
  against: string;
  changed: Array<{ key: string; from: unknown; to: unknown; effect: string }>;
  numbers: Array<{ what: string; from: string; to: string }>;
}

export interface ServeReport {
  engine: ServeEngine;
  resolved: {
    gpu: string | null;
    gpuMemoryGb: number | null;
    sm: number | null;
    gpus: number;
    tp: number;
    pp: number;
    dp: number;
    expertParallel: boolean;
    dtype: string;
    quant: string | null;
    kvCacheDtype: string;
    servedLen: number | null;
    servedLenSource: string;
    derivedMaxLen: number | null;
    memFraction: number | null;
    maxNumSeqs: number | null;
    /** The engine release whose defaults and tables were applied. */
    engineVersion: string | null;
    /** True when no version was given and the newest pinned release was assumed. */
    engineVersionAssumed: boolean;
    /** Every default this report filled in, as `name value (why)`. */
    defaultsAssumed: string[];
  };
  checked: string[];
  skipped: Array<{ check: string; reason: string }>;
  findings: ServeFinding[];
  memory: ServeMemory | null;
  change: ServeChange | null;
  basis: string;
  /** What each engine variable in the launch's environment did to the prediction (serveEnv.ts). Absent when there was none. */
  environment?: LaunchEnvEffect[];
}

/**
 * What scripts/serve-check-validation.ts measures today, quoted in every
 * report. serveCheckValidation.test.ts recomputes it from the committed data
 * and fails when the two disagree, so the sentence cannot outlive the numbers.
 */
export const SERVE_VALIDATION = {
  llmdRuns: 16, llmdKvMae: 0.33, poolLogs: 21, poolTokensMae: 1.07, poolConcMae: 3.95, e2eLogs: 9, e2eKvMedian: 7.63,
  /** Table D, the CUDA graph term against vLLM's printed estimate, out-of-sample rows without #50780 (GiB). */
  graphLogs: 10, graphMaeGib: 0.38, graphConstantMaeGib: 0.63,
  /** Table E, vision-language launches end to end, KV GiB. */
  mmLogs: 10, mmKvMedian: 5.96,
} as const;

export const SERVE_BASIS =
  'Predicted from config.json, the engine flags and the card, not measured. Memory follows each engine\'s own arithmetic, ported from its source '
  + '(vLLM\'s KV cache groups and blocks, SGLang\'s mem_fraction_static formula, llama.cpp\'s sliding-window cells); the terms an engine measures '
  + 'at startup (vLLM\'s activation peak, non-torch memory and CUDA graph pool) are estimates and are marked as such. '
  + `Checked against vLLM's own logged numbers: ${SERVE_VALIDATION.llmdRuns} llm-d-planner H100 runs, KV memory mean absolute error ${SERVE_VALIDATION.llmdKvMae}% (in-sample for one fitted factor); `
  + `given the KV memory vLLM logged, ${SERVE_VALIDATION.poolLogs} public logs, token count ${SERVE_VALIDATION.poolTokensMae}% and concurrency ${SERVE_VALIDATION.poolConcMae}%; `
  + `end to end on ${SERVE_VALIDATION.e2eLogs} public logs, median ${SERVE_VALIDATION.e2eKvMedian}% with outliers past 100%; vision-language launches end to end on ${SERVE_VALIDATION.mmLogs} public logs, median ${SERVE_VALIDATION.mmKvMedian}%; `
  + `the CUDA graph term against the estimate vLLM printed, ${SERVE_VALIDATION.graphLogs} held-out public logs, mean absolute error ${SERVE_VALIDATION.graphMaeGib} GiB (scripts/serve-check-validation.ts). `
  + 'Template checks read files and render four fixed conversations with @huggingface/jinja (one passes the tool result as content parts, the form vLLM and SGLang use) to find calls the template never defines and tool results it drops; they cannot prove two stacks produce the same prompt.';
/** When the config gives no layer geometry and only the graph is sized. */
export const SERVE_BASIS_UPPER_BOUND =
  'The config gave no layer geometry, so memory was sized from the graph alone: the engine\'s reserve (activation profiling, CUDA graphs, '
  + 'communication buffers) is not counted and the card\'s nominal GB is used, so every KV capacity and concurrency here is an upper bound.';

// ── Support tables (small, cited) ────────────────────────────────────────────

/** CUDA compute capability x10 for the cards in `hardwareSpecs`. Apple / TPU have none. */
export const CARD_SM: Record<string, number> = {
  'b200': 100, 'h200': 90, 'h100-sxm': 90, 'a100-80g': 80, 'a100-40g': 80,
  'l40s': 89, 'l4': 89, 'a10g': 86, 't4': 75, 'v100': 70, 'rtx-4090': 89, 'rtx-3090': 86,
  // Serve-check cards below (SERVE_EXTRA_CARDS): CUDA compute capability from NVIDIA's public list (developer.nvidia.com/cuda-gpus).
  'a40': 86, 'gh200-96g': 90, 'gh200-144g': 90, 'rtx-pro-6000': 120,
};

/**
 * Cards serve-check sizes but the rest of the app does not price: memory from
 * the public spec sheets, compute capability only where NVIDIA publishes it.
 * Kept here, not in hardwareSpecs.ts, because every other estimator reads that
 * table for FLOPs and prices, and these entries carry only what serving needs.
 *   A40: 48 GB GDDR6, 696 GB/s, sm86 (NVIDIA A40 datasheet).
 *   GH200: the Hopper GPU of the Grace Hopper superchip, 96 GB HBM3 at 4 TB/s or
 *     144 GB HBM3e at 4.9 TB/s (NVIDIA GH200 datasheet); sm90. Only GPU memory
 *     is counted: vLLM does not place KV in the Grace LPDDR5X by default.
 *   RTX PRO 6000 Blackwell: 96 GB GDDR7, 1.79 TB/s, sm120 (NVIDIA RTX PRO 6000
 *     Blackwell datasheet).
 *   Ascend 910B: 64 GB HBM per NPU (Huawei Ascend 910B spec sheets, 910B2 /
 *     910B3). Not a CUDA card, so no compute capability and no quant-support row;
 *     served by vLLM-Ascend / MindIE, whose reserve is not modelled.
 * The FLOPs columns are filled for type completeness and are not read by serve-check.
 */
export const SERVE_EXTRA_CARDS: GpuHardware[] = [
  { id: 'a40', label: 'A40 (48 GB)', tier: 'datacenter', memoryGB: 48, bf16TFLOPS: 149.7, fp32TFLOPS: 37.4, memBandwidthGBs: 696, nvlinkGBs: 0, nodeEgressGBs: 0 },
  { id: 'gh200-96g', label: 'GH200 (96 GB HBM3)', tier: 'datacenter', memoryGB: 96, bf16TFLOPS: 989, fp32TFLOPS: 67, memBandwidthGBs: 4000, nvlinkGBs: 450, nodeEgressGBs: 400 },
  { id: 'gh200-144g', label: 'GH200 (144 GB HBM3e)', tier: 'datacenter', memoryGB: 144, bf16TFLOPS: 989, fp32TFLOPS: 67, memBandwidthGBs: 4900, nvlinkGBs: 450, nodeEgressGBs: 400 },
  { id: 'rtx-pro-6000', label: 'RTX PRO 6000 Blackwell (96 GB)', tier: 'datacenter', memoryGB: 96, bf16TFLOPS: 0, fp32TFLOPS: 0, memBandwidthGBs: 1792, nvlinkGBs: 0, nodeEgressGBs: 0 },
  { id: 'ascend-910b', label: 'Ascend 910B (64 GB)', tier: 'datacenter', memoryGB: 64, bf16TFLOPS: 0, fp32TFLOPS: 0, memBandwidthGBs: 1600, nvlinkGBs: 0, nodeEgressGBs: 0 },
];

/** The base card id of a card whose memory was overridden (`h100-sxm@95.08` -> `h100-sxm`). */
const baseCardId = (id: string) => id.split('@')[0];
/** Compute capability x10 of a card, or null (Ascend, TPU, Apple, a custom card with no base). */
export const smOfCard = (id: string): number | null => CARD_SM[baseCardId(id)] ?? null;

/**
 * The card serve-check sizes: a card id or unambiguous prefix from the app's
 * table or SERVE_EXTRA_CARDS, optionally with its memory replaced by
 * `memGiB` (the --gpu-mem flag: GiB as torch reports the total, the figure
 * vLLM multiplies by --gpu-memory-utilization). `memGiB` alone gives a custom
 * card with no compute capability.
 */
export function resolveServeGpu(id: string | undefined, memGiB?: number): GpuHardware | null {
  let base: GpuHardware | null = null;
  if (id != null && id !== '' && id !== 'custom') {
    const norm = (s: string) => s.toLowerCase().replace(/[^a-z0-9]/g, '');
    const want = norm(id);
    base = SERVE_EXTRA_CARDS.find(g => norm(g.id) === want) ?? null;
    if (!base) {
      const extraHits = SERVE_EXTRA_CARDS.filter(g => norm(g.id).startsWith(want) || norm(g.label).startsWith(want));
      const main = resolveLayoutGpu(id);
      if (main && !extraHits.length) base = main;
      else if (!main && extraHits.length === 1) base = extraHits[0];
      else if (main && extraHits.length) base = null; // ambiguous across the two tables
    }
    if (!base) return null;
  }
  if (memGiB == null) return base;
  if (!(memGiB > 0)) return null;
  const g = Math.round(memGiB * 100) / 100;
  return {
    ...(base ?? { id: 'custom', label: 'custom card', tier: 'datacenter' as const, bf16TFLOPS: 0, fp32TFLOPS: 0, memBandwidthGBs: 0, nvlinkGBs: 0, nodeEgressGBs: 0 }),
    id: `${base?.id ?? 'custom'}@${g}`,
    label: `${base ? base.label.replace(/\s*\(.*\)$/, '') : 'custom card'} (${g} GiB, --gpu-mem)`,
    memoryGB: Math.round((g * GiB / 1e9) * 100) / 100,
  };
}

const VLLM_QUANT_TABLE = 'vLLM docs, "Supported Hardware" quantization table (docs.vllm.ai/en/latest/features/quantization/)';

/**
 * What each quant method needs from the card. `nativeSm` is where the method
 * runs on its own kernels; `fallbackSm` is where it still runs, slower or
 * weight-only; below `fallbackSm` the engine refuses it.
 */
export interface QuantSupport {
  method: string;
  nativeSm: number;
  fallbackSm: number;
  fallbackNote: string | null;
  source: string;
}
export const QUANT_SUPPORT: QuantSupport[] = [
  { method: 'fp8', nativeSm: 89, fallbackSm: 75,
    fallbackNote: 'runs as weight-only W8A16 through the FP8 Marlin kernel: weights are stored in fp8, the matmuls run in 16 bits, so the memory saving is there and the FP8 compute speedup is not',
    source: 'vLLM docs, FP8 W8A8: "FP8 computation is supported on NVIDIA GPUs with compute capability >= 8.9"; "FP8 models will run on compute capability >= 7.5 (Turing) as weight-only W8A16, utilizing FP8 Marlin" (docs.vllm.ai/en/latest/features/quantization/llm_compressor/fp8/)' },
  { method: 'mxfp4', nativeSm: 90, fallbackSm: 80,
    fallbackNote: 'runs on Ampere and Ada through the Marlin MXFP4 MoE kernel (weight-only), not the Hopper / Blackwell MXFP4 path',
    source: 'vLLM gpt-oss recipe: "GPT-OSS works on Ampere devices by default, using the TRITON_ATTN attention backend and Marlin MXFP4 MoE"; the quantization table footnote: "Turing does not support Marlin MXFP4" (docs.vllm.ai/projects/recipes/en/latest/OpenAI/GPT-OSS.html)' },
  { method: 'nvfp4', nativeSm: 100, fallbackSm: 75,
    fallbackNote: 'FP4 tensor cores are Blackwell (sm100) only; elsewhere the weights run weight-only through the Marlin FP4 kernel',
    source: `${VLLM_QUANT_TABLE}: Marlin (GPTQ/AWQ/FP8/FP4) supported from Turing` },
  { method: 'awq', nativeSm: 75, fallbackSm: 75, fallbackNote: null, source: `${VLLM_QUANT_TABLE}: AWQ not on Volta (sm70)` },
  { method: 'gptq', nativeSm: 70, fallbackSm: 70, fallbackNote: null, source: `${VLLM_QUANT_TABLE}: GPTQ Volta and later` },
  { method: 'marlin', nativeSm: 75, fallbackSm: 75, fallbackNote: null, source: `${VLLM_QUANT_TABLE}: Marlin (GPTQ/AWQ/FP8/FP4) not on Volta` },
  { method: 'int8', nativeSm: 75, fallbackSm: 75, fallbackNote: null, source: `${VLLM_QUANT_TABLE}: llm-compressor INT8 (W8A8) not on Volta` },
  { method: 'bitsandbytes', nativeSm: 70, fallbackSm: 70, fallbackNote: null, source: `${VLLM_QUANT_TABLE}: bitsandbytes Volta and later` },
  { method: 'gguf', nativeSm: 70, fallbackSm: 70, fallbackNote: null, source: `${VLLM_QUANT_TABLE}: GGUF Volta and later` },
];
const BF16_MIN_SM = 80;
const BF16_SOURCE = 'bf16 tensor cores start at Ampere (sm80); vLLM refuses an explicit --dtype bfloat16 below it ("Bfloat16 is only supported on GPUs with compute capability of at least 8.0")';

/** llama.cpp GGUF quant types, bits per weight, measured on Llama-3.1-8B by llama.cpp's own README. */
export const GGUF_BPW: Record<string, number> = {
  IQ1_S: 2.0042, IQ1_M: 2.146, IQ2_XXS: 2.3824, IQ2_XS: 2.5882, IQ2_S: 2.7403, IQ2_M: 2.9294,
  IQ3_XXS: 3.2548, IQ3_XS: 3.4977, IQ3_S: 3.6606, IQ3_M: 3.7628, IQ4_XS: 4.4597, IQ4_NL: 4.6818,
  Q2_K_S: 2.9697, Q2_K: 3.1593, Q3_K_S: 3.6429, Q3_K_M: 3.996, Q3_K_L: 4.2979,
  Q4_K_S: 4.6672, Q4_K_M: 4.8944, Q5_K_S: 5.5704, Q5_K_M: 5.7036, Q6_K: 6.5633, Q8_0: 8.5008,
  F16: 16.0005, BF16: 16, F32: 32, MXFP4: 4.25,
};
export const GGUF_BPW_SOURCE = 'llama.cpp tools/quantize/README.md, bits/weight measured on meta-llama/Llama-3.1-8B';
/** llama.cpp KV cache types, bytes per value (ggml block sizes: q8_0 is 34 bytes per 32 values, ...). */
const GGUF_KV_BYTES: Record<string, number> = {
  f32: 4, f16: 2, bf16: 2, q8_0: 34 / 32, q4_0: 18 / 32, q4_1: 20 / 32, iq4_nl: 18 / 32, q5_0: 22 / 32, q5_1: 24 / 32,
};

/** Engine sampler defaults, applied when neither the model nor the request says otherwise. */
const ENGINE_SAMPLER_DEFAULTS: Record<ServeEngine, SamplerSettings & { source: string }> = {
  // OpenAI-compatible defaults used when --generation-config vllm turns the model's file off.
  vllm: { temperature: 1, top_p: 1, top_k: 0, repetition_penalty: 1, presence_penalty: 0, source: 'vLLM SamplingParams defaults (temperature 1.0, top_p 1.0, top_k off, repetition_penalty 1.0)' },
  sglang: { temperature: 1, top_p: 1, top_k: 0, repetition_penalty: 1, presence_penalty: 0, source: 'SGLang sampling defaults when not taken from the model (temperature 1.0, top_p 1.0, top_k off)' },
  llamacpp: { temperature: 0.8, top_p: 0.95, top_k: 40, repetition_penalty: 1, presence_penalty: 0, source: 'llama.cpp tools/server/README.md: --temp 0.80, --top-k 40, --top-p 0.95, --repeat-penalty 1.00 (and --min-p 0.05)' },
};

/**
 * Known places where a model's shipped template or recommended settings and
 * what an engine does were reported to diverge. Small on purpose: each entry
 * cites a public report; nothing here is a guess about a family.
 */
export interface KnownServeIssue {
  id: string;
  /** Matched against model_type and the model id. */
  match: RegExp;
  /** Engines it applies to; others get an info line saying why not. */
  engines: ServeEngine[];
  severity: 'warn' | 'info';
  title: string;
  detail: string;
  fix: string;
  source: string;
  /** When given, the issue only fires if this holds. */
  when?: (ctx: { args: ServeArgs; sampler: SamplerSettings }) => boolean;
}
export const KNOWN_SERVE_ISSUES: KnownServeIssue[] = [
  {
    id: 'gpt-oss-jinja-vs-harmony', match: /gpt[_-]?oss/i, engines: ['sglang', 'llamacpp'], severity: 'warn',
    title: 'gpt-oss: the Jinja chat template in the repo was reported to diverge from the harmony training format',
    detail: 'Same weights, same payload, same harness: 0.400 on vllm-mlx against 0.650 on Ollama on a 20-task agentic benchmark. The bundled template differs from harmony in developer-block order, tool-call header placement and tool-result wrapping. An engine that renders the Jinja template inherits that; vLLM renders gpt-oss through openai-harmony instead.',
    fix: 'Render through openai-harmony, or diff a rendered 5-message conversation with tool calls against harmony\'s output before serving.',
    source: 'github.com/waybarrios/vllm-mlx/issues/568; vLLM gpt-oss recipe (openai-harmony rendering)',
  },
  {
    id: 'kimi-k2-tool-calls', match: /kimi[_-]?k2/i, engines: ['vllm', 'sglang', 'llamacpp'], severity: 'warn',
    title: 'Kimi K2: tool-call accuracy and decoding parameters vary by host',
    detail: 'Moonshot\'s K2 Vendor Verifier measured tool-call schema accuracy from 100% (Moonshot) down to 87.22% (a vLLM deployment) for kimi-k2-thinking, and says a significant share of discrepancies came from decoding-parameter misuse.',
    fix: 'Set the K2 tool-call parser (--tool-call-parser kimi_k2), keep the model card\'s temperature, and run the vendor verifier before taking traffic.',
    source: 'github.com/MoonshotAI/K2-Vendor-Verifier; kimi.com/blog/kimi-vendor-verifier',
  },
  {
    id: 'qwen3-greedy', match: /^qwen3/i, engines: ['vllm', 'sglang', 'llamacpp'], severity: 'warn',
    title: 'Qwen3 is served with temperature 0 (greedy)',
    detail: 'The Qwen3 model card says not to use greedy decoding in thinking mode: it can cause performance degradation and endless repetition.',
    fix: 'Use the model card\'s values (thinking: temperature 0.6, top_p 0.95, top_k 20).',
    source: 'Qwen3 model card, "Best Practices" (huggingface.co/Qwen/Qwen3-8B)',
    when: ({ sampler }) => sampler.temperature === 0,
  },
  {
    id: 'qwen35-small-thinking-loops', match: /qwen3\.?5[-_ ]?(0\.8|2)b/i, engines: ['vllm'], severity: 'warn',
    title: 'A small Qwen3.5 is launched with thinking on, which its model card warns about',
    detail: 'The 0.8B and 2B cards say these sizes run non-thinking by default and are more prone to thinking loops than the other Qwen3.5 models, even at the recommended sampling, which can stop generation terminating. In the published weight-space logs, 93% of unedited 0.8B MATH-500 answers with thinking on ran to the 32,768-token cap.',
    fix: 'Drop enable_thinking from --default-chat-template-kwargs unless you measured it on your own traffic, and set a max_tokens you can afford per request.',
    source: 'huggingface.co/Qwen/Qwen3.5-0.8B and Qwen3.5-2B; github.com/RikiyaT/lm_understand-logs (exp8_math/eval/unedited/merged.json, math500.cut_share)',
    when: ({ args }) => args.chatTemplateKwargs?.enable_thinking === true,
  },
];

/**
 * Sampling a model card recommends where the repo ships no generation_config.json,
 * so the file comparison has no reference. One row per model whose card was read:
 * values differ by mode, and a family's card is not evidence for its other sizes.
 */
export interface CardSampler {
  id: string;
  /** Matched against the model id and name. */
  match: RegExp;
  /** The mode a request gets when the launch does not set enable_thinking. */
  thinkingByDefault: boolean;
  /** Every row the card recommends for the mode: a card lists several, by task, and any of them is a legal choice. */
  thinking: SamplerSettings[];
  nonThinking: SamplerSettings[];
  source: string;
}

export const CARD_SAMPLERS: CardSampler[] = [
  {
    id: 'qwen3.5-small', match: /qwen3\.?5[-_ ]?(0\.8|2)b/i, thinkingByDefault: false,
    thinking: [
      { temperature: 1, top_p: 0.95, top_k: 20, presence_penalty: 1.5, repetition_penalty: 1 }, // text
      { temperature: 0.6, top_p: 0.95, top_k: 20, presence_penalty: 0, repetition_penalty: 1 }, // VL or precise coding
      { temperature: 0.6, top_p: 0.95, top_k: 20, presence_penalty: 1.5, repetition_penalty: 1 }, // the benchmark footnote
    ],
    nonThinking: [
      { temperature: 1, top_p: 1, top_k: 20, presence_penalty: 2, repetition_penalty: 1 }, // text
      { temperature: 0.7, top_p: 0.8, top_k: 20, presence_penalty: 1.5, repetition_penalty: 1 }, // VL
    ],
    source: 'huggingface.co/Qwen/Qwen3.5-0.8B and Qwen3.5-2B, best practices and benchmark footnote',
  },
];

// ── Command-line parsing ────────────────────────────────────────────────────

/** Shell-style split: quotes, backslash escapes, line continuations. */
export function tokenizeCommand(cmd: string): string[] {
  const out: string[] = [];
  let cur = '';
  let has = false;
  let q: '"' | "'" | null = null;
  const s = cmd.replace(/\\\r?\n/g, ' ');
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (q) {
      if (ch === q) { q = null; continue; }
      if (ch === '\\' && q === '"' && i + 1 < s.length && /["\\$`]/.test(s[i + 1])) { cur += s[++i]; continue; }
      cur += ch;
      continue;
    }
    if (ch === '"' || ch === "'") { q = ch; has = true; continue; }
    if (ch === '\\' && i + 1 < s.length) { cur += s[++i]; has = true; continue; }
    if (/\s/.test(ch)) { if (has || cur) { out.push(cur); cur = ''; has = false; } continue; }
    cur += ch;
    has = true;
  }
  if (has || cur) out.push(cur);
  return out;
}

/** Which engine a command line launches, or null. */
export function detectEngine(tokens: string[]): ServeEngine | null {
  const joined = tokens.join(' ');
  if (/\bsglang(\.launch_server|\s+serve)\b|sglang\.launch_server/.test(joined)) return 'sglang';
  if (/(^|\s|\/)vllm\s+serve\b|vllm\.entrypoints/.test(joined)) return 'vllm';
  if (/(^|\s|\/)(llama-server|llama-cli|llama-run|server)(\s|$)/.test(joined) && /(^|\s)(-m|--model|-hf|-hfr|--hf-repo)(\s|=)/.test(joined)) return 'llamacpp';
  if (/(^|\s|\/)llama-(server|cli)(\s|$)/.test(joined)) return 'llamacpp';
  return null;
}

/** "32768", "32k", "128K", "1m". vLLM accepts the suffixed form too. */
export function readTokenCount(v: unknown): number | null {
  if (typeof v === 'number') return Number.isInteger(v) && v > 0 ? v : null;
  const m = /^\s*(\d+(?:\.\d+)?)\s*([kKmM]?)\s*$/.exec(String(v ?? ''));
  if (!m) return null;
  const mult = m[2] === '' ? 1 : /k/i.test(m[2]) ? 1024 : 1024 * 1024;
  const n = Math.round(Number(m[1]) * mult);
  return n > 0 ? n : null;
}

/**
 * vLLM's human_readable_int (vllm/engine/arg_utils.py): lower-case k / m / g / t
 * are decimal, upper-case K / M / G / T binary ("8G" = 8 x 2^30, "8g" = 8e9).
 */
export function readHumanBytes(v: unknown): number | null {
  const m = /^\s*(\d+(?:\.\d+)?)\s*([kKmMgGtT]?)\s*$/.exec(String(v ?? ''));
  if (!m) return null;
  const pow = { '': 0, k: 1, m: 2, g: 3, t: 4 }[m[2].toLowerCase() as '' | 'k' | 'm' | 'g' | 't'];
  const base = m[2] && m[2] === m[2].toUpperCase() ? 1024 : 1000;
  const n = Math.round(Number(m[1]) * base ** pow);
  return n > 0 ? n : null;
}

const num = (v: unknown): number | null => {
  const n = typeof v === 'number' ? v : typeof v === 'string' && v.trim() !== '' ? Number(v) : NaN;
  return Number.isFinite(n) ? n : null;
};
const posInt = (v: unknown): number | null => {
  const n = num(v);
  return n != null && Number.isInteger(n) && n > 0 ? n : null;
};
function parseJsonObject(v: string | undefined): Record<string, unknown> | null {
  if (v == null) return null;
  try {
    const o = JSON.parse(v);
    return o && typeof o === 'object' && !Array.isArray(o) ? (o as Record<string, unknown>) : null;
  } catch { return null; }
}

/** Flags that take no value, per engine. Anything else followed by a non-flag token takes it. */
const BOOL_FLAGS = new Set([
  '--enable-expert-parallel', '--enable-auto-tool-choice', '--trust-remote-code', '--enforce-eager', '--enable-prefix-caching',
  '--no-enable-prefix-caching', '--enable-chunked-prefill', '--disable-log-requests', '--disable-log-stats', '--enable-reasoning',
  '--enable-ep-moe', '--enable-dp-attention', '--disable-radix-cache', '--disable-cuda-graph', '--enable-torch-compile', '--enable-lora',
  '--jinja', '--no-jinja', '-cb', '--cont-batching', '-nocb', '--no-cont-batching', '-kvu', '--kv-unified',
  '-no-kvu', '--no-kv-unified', '--swa-full', '--mlock', '--no-mmap', '--verbose', '-v', '--metrics', '--embedding', '--embeddings', '--async-scheduling', '--skip-mm-profiling', '--enable-extensible-kv-cache', '--no-enable-extensible-kv-cache',
]);

/**
 * Parse a launch command for any of the three engines. `engineHint` wins over
 * detection (a wrapper script hides the binary name).
 */
export function parseServeCommand(cmd: string | string[], engineHint?: ServeEngine): ParsedServeCommand {
  // `VLLM_USE_V1=0 vllm serve ...` / `env X=1 python -m sglang.launch_server ...`: the assignments are the launch's environment, not flags.
  const { env, rest: tokens } = splitEnvPrefix(Array.isArray(cmd) ? cmd : tokenizeCommand(cmd));
  const engine = engineHint ?? detectEngine(tokens);
  const flags = new Map<string, string | true>();
  const positional: string[] = [];
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    // `python -m sglang.launch_server`: the interpreter's -m, not llama.cpp's.
    if (t === '-m' && i > 0 && /(^|\/)python[\d.]*$/.test(tokens[i - 1])) { positional.push(tokens[++i] ?? ''); continue; }
    if (/^--?[A-Za-z]/.test(t)) {
      const eq = t.indexOf('=');
      if (eq > 0) { flags.set(t.slice(0, eq), t.slice(eq + 1)); continue; }
      const next = tokens[i + 1];
      if (BOOL_FLAGS.has(t) || next == null || (/^--?[A-Za-z]/.test(next))) { flags.set(t, true); continue; }
      flags.set(t, next);
      i++;
      continue;
    }
    positional.push(t);
  }
  const used = new Set<string>();
  const get = (...names: string[]): string | undefined => {
    for (const n of names) {
      if (flags.has(n)) {
        used.add(n);
        const v = flags.get(n);
        return v === true ? 'true' : v;
      }
    }
    return undefined;
  };
  const has = (...names: string[]) => names.some(n => { if (flags.has(n)) { used.add(n); return true; } return false; });
  const args: ServeArgs = {};
  const setNum = (k: keyof ServeArgs, v: string | undefined, reader: (x: unknown) => number | null = posInt) => {
    if (v == null) return;
    const n = reader(v);
    if (n != null) (args as Record<string, unknown>)[k] = n;
  };

  if (engine === 'vllm' || engine === 'sglang') {
    if (engine === 'vllm') {
      const si = positional.findIndex(p => p === 'serve');
      const pm = si >= 0 ? positional[si + 1] : undefined;
      args.model = get('--model') ?? pm;
      setNum('tp', get('--tensor-parallel-size', '-tp'));
      setNum('pp', get('--pipeline-parallel-size', '-pp'));
      setNum('dp', get('--data-parallel-size', '-dp'));
      if (has('--enable-expert-parallel')) args.expertParallel = true;
      setNum('maxModelLen', get('--max-model-len'), readTokenCount);
      setNum('maxNumSeqs', get('--max-num-seqs'));
      setNum('gpuMemoryUtilization', get('--gpu-memory-utilization'), num);
      const rope = parseJsonObject(get('--rope-scaling'));
      const hfo = parseJsonObject(get('--hf-overrides'));
      if (rope) args.ropeScaling = rope;
      if (hfo?.rope_scaling && typeof hfo.rope_scaling === 'object') args.ropeScaling = hfo.rope_scaling as Record<string, unknown>;
      if (hfo && posInt(hfo.max_position_embeddings) != null) args.maxPositionOverride = posInt(hfo.max_position_embeddings)!;
      args.generationConfigMode = get('--generation-config');
      const ogc = parseJsonObject(get('--override-generation-config'));
      if (ogc) args.samplerFlags = readSampler(ogc);
      const ctk = parseJsonObject(get('--default-chat-template-kwargs'));
      if (ctk) args.chatTemplateKwargs = ctk;
      if (has('--enable-auto-tool-choice')) args.enableAutoToolChoice = true;
      setNum('maxNumBatchedTokens', get('--max-num-batched-tokens'), readTokenCount);
      if (has('--enforce-eager')) args.enforceEager = true;
      setNum('blockSize', get('--block-size'));
      const pins = { revision: get('--revision'), codeRevision: get('--code-revision'), tokenizerRevision: get('--tokenizer-revision') };
      if (pins.revision || pins.codeRevision || pins.tokenizerRevision) args.revisionPins = Object.fromEntries(Object.entries(pins).filter(([, v]) => v)) as ServeArgs['revisionPins'];
      setNum('kvCacheMemoryBytes', get('--kv-cache-memory-bytes'), readHumanBytes);
      const lim = get('--limit-mm-per-prompt');
      if (lim != null) {
        const o = parseJsonObject(lim) ?? Object.fromEntries(lim.split(',').map(kv => kv.split('=')).filter(x => x.length === 2).map(([k, v]) => [k.trim(), Number(v)]));
        const out: Record<string, number> = {};
        for (const [k, v] of Object.entries(o)) { const n = typeof v === 'object' && v ? Number((v as Record<string, unknown>).count ?? NaN) : Number(v); if (Number.isFinite(n) && n >= 0) out[k] = n; }
        if (Object.keys(out).length) args.limitMmPerPrompt = out;
      }
      const mpk = parseJsonObject(get('--mm-processor-kwargs'));
      if (mpk) args.mmProcessorKwargs = mpk;
      if (has('--skip-mm-profiling')) args.skipMmProfiling = true;
      const mmTp = get('--mm-encoder-tp-mode');
      if (mmTp) args.mmEncoderTpMode = mmTp.trim().toLowerCase();
      const cc = parseJsonObject(get('--compilation-config', '-cc', '-O'));
      if (cc) {
        if (Array.isArray(cc.cudagraph_capture_sizes)) args.cudagraphCaptureSizes = (cc.cudagraph_capture_sizes as unknown[]).map(Number).filter(n => Number.isInteger(n) && n > 0);
        if (posInt(cc.max_cudagraph_capture_size) != null) args.maxCudagraphCaptureSize = posInt(cc.max_cudagraph_capture_size)!;
        if (cc.cudagraph_mode != null) args.cudagraphMode = String(cc.cudagraph_mode).toUpperCase();
      }
      const spec = parseJsonObject(get('--speculative-config'));
      if (spec && posInt(spec.num_speculative_tokens) != null) args.numSpeculativeTokens = posInt(spec.num_speculative_tokens)!;
    } else {
      args.model = get('--model-path', '--model');
      setNum('tp', get('--tp-size', '--tp', '--tensor-parallel-size'));
      setNum('pp', get('--pp-size', '--pipeline-parallel-size'));
      setNum('dp', get('--dp-size', '--dp', '--data-parallel-size'));
      setNum('epSize', get('--ep-size', '--ep', '--expert-parallel-size'));
      if (has('--enable-ep-moe') || (args.epSize != null && args.epSize > 1)) args.expertParallel = true;
      setNum('maxModelLen', get('--context-length'), readTokenCount);
      setNum('maxNumSeqs', get('--max-running-requests'));
      setNum('memFractionStatic', get('--mem-fraction-static'), num);
      const over = parseJsonObject(get('--json-model-override-args'));
      if (over?.rope_scaling && typeof over.rope_scaling === 'object') args.ropeScaling = over.rope_scaling as Record<string, unknown>;
      if (over && posInt(over.max_position_embeddings) != null) args.maxPositionOverride = posInt(over.max_position_embeddings)!;
      args.generationConfigMode = get('--sampling-defaults');
      setNum('chunkedPrefillSize', get('--chunked-prefill-size'), num);
      if (has('--disable-cuda-graph')) args.enforceEager = true;
      if (has('--enable-dp-attention')) args.dpAttention = true;
      if (/deepep/i.test(get('--moe-a2a-backend') ?? '')) args.deepep = true;
    }
    args.dtype = get('--dtype');
    args.quantization = get('--quantization', '-q');
    args.kvCacheDtype = get('--kv-cache-dtype');
    args.chatTemplate = get('--chat-template');
    args.toolCallParser = get('--tool-call-parser');
    args.reasoningParser = get('--reasoning-parser');
  } else if (engine === 'llamacpp') {
    const m = get('-m', '--model');
    const hf = get('-hf', '-hfr', '--hf-repo');
    const hff = get('-hff', '--hf-file');
    args.model = m ?? hf;
    args.ggufFile = hff ?? m ?? (hf ? (hf.includes(':') ? hf : `${hf}:Q4_K_M`) : undefined);
    const c = get('-c', '--ctx-size');
    if (c != null) { const n = num(c); if (n != null && n >= 0) args.ctxSize = n; }
    const ngl = get('-ngl', '--gpu-layers', '--n-gpu-layers');
    if (ngl != null) args.nGpuLayers = ngl === 'all' || ngl === 'auto' ? ngl : (posInt(ngl) ?? (num(ngl) === 0 ? 0 : 'auto'));
    const np = get('-np', '--parallel', '--n-parallel');
    if (np != null) { const n = num(np); if (n != null && n > 0) args.nParallel = n; }
    if (has('-kvu', '--kv-unified')) args.kvUnified = true;
    if (has('-no-kvu', '--no-kv-unified')) args.kvUnified = false;
    args.cacheTypeK = get('-ctk', '--cache-type-k');
    args.cacheTypeV = get('-ctv', '--cache-type-v');
    args.ropeScalingType = get('--rope-scaling');
    setNum('ropeScale', get('--rope-scale'), num);
    setNum('yarnOrigCtx', get('--yarn-orig-ctx'));
    args.chatTemplate = get('--chat-template', '--chat-template-file');
    const s: SamplerSettings = {};
    const t = num(get('--temp', '--temperature')); if (t != null) s.temperature = t;
    const tp = num(get('--top-p')); if (tp != null) s.top_p = tp;
    const tk = num(get('--top-k')); if (tk != null) s.top_k = tk;
    const rp = num(get('--repeat-penalty')); if (rp != null) s.repetition_penalty = rp;
    const pp = num(get('--presence-penalty')); if (pp != null) s.presence_penalty = pp;
    if (Object.keys(s).length) args.samplerFlags = s;
    setNum('nUbatch', get('-ub', '--ubatch-size'));
    if (has('--swa-full')) args.swaFull = true;
    // Multi-GPU layer split is the default; -sm / -ts only shift the split.
  }
  has('--trust-remote-code');
  if (flags.size) args.flags = [...flags.keys()];
  if (Object.keys(env).length) args.env = env;
  for (const k of Object.keys(args) as Array<keyof ServeArgs>) if (args[k] == null) delete args[k];
  const ignored = [...flags.keys()].filter(f => !used.has(f));
  return { engine, args, ignored };
}

/** A sampler object from snake or camel case. */
export function readSampler(raw: unknown): SamplerSettings {
  const r = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
  const out: SamplerSettings = {};
  const pick = (k: keyof SamplerSettings, ...names: string[]) => {
    for (const n of names) { const v = num(r[n]); if (v != null) { out[k] = v; return; } }
  };
  pick('temperature', 'temperature', 'temp');
  pick('top_p', 'top_p', 'topP');
  pick('top_k', 'top_k', 'topK');
  pick('repetition_penalty', 'repetition_penalty', 'repetitionPenalty', 'repeat_penalty');
  pick('presence_penalty', 'presence_penalty', 'presencePenalty');
  return out;
}

/**
 * A `serve` object from an API body: `{ engine?, command?, args?, gpu?, gpus?,
 * sampler?, tokenizer_config?, chat_template?, generation_config?, model_id? }`.
 * `command` is parsed; `args` (already-parsed ServeArgs) wins key by key.
 */
export function readServeSpec(raw: unknown): {
  engine: ServeEngine; args: ServeArgs; ignored: string[]; gpu?: string; gpus?: number; sampler?: SamplerSettings;
  tokenizerConfig?: Record<string, unknown> | null; chatTemplateFile?: string | null; generationConfig?: Record<string, unknown> | null; modelId?: string;
} | { error: string } {
  if (raw == null || typeof raw !== 'object') return { error: '`serve` must be an object.' };
  const r = raw as Record<string, unknown>;
  const hint = r.engine == null ? undefined : String(r.engine).toLowerCase().replace(/[^a-z]/g, '');
  const engineHint: ServeEngine | undefined | null = hint === 'llamacpp' || hint === 'llama' ? 'llamacpp' : hint === 'vllm' || hint === 'sglang' ? hint : hint == null ? undefined : null;
  if (engineHint === null) return { error: '`serve.engine` must be one of vllm, sglang, llamacpp.' };
  const parsed = typeof r.command === 'string' ? parseServeCommand(r.command, engineHint) : { engine: engineHint ?? null, args: {} as ServeArgs, ignored: [] as string[] };
  const engine = parsed.engine;
  if (!engine) return { error: 'Could not tell the engine from `serve.command`; pass `serve.engine` (vllm, sglang or llamacpp).' };
  const args: ServeArgs = { ...parsed.args, ...(r.args && typeof r.args === 'object' ? (r.args as ServeArgs) : {}) };
  const gpus = r.gpus == null ? undefined : posInt(r.gpus);
  if (r.gpus != null && gpus == null) return { error: '`serve.gpus` must be a positive integer.' };
  const gpu = r.gpu == null ? undefined : String(r.gpu);
  if (gpu != null && !resolveServeGpu(gpu)) return { error: `\`serve.gpu\` "${gpu}" is not a card id or an unambiguous prefix (h100, h200, b200, a100-80g, a100-40g, l40s, l4, a10g, t4, v100, ...).` };
  const obj = (v: unknown) => (v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : null);
  return {
    engine, args, ignored: parsed.ignored, gpu, gpus: gpus ?? undefined,
    sampler: r.sampler != null ? readSampler(r.sampler) : undefined,
    tokenizerConfig: obj(r.tokenizer_config ?? r.tokenizerConfig),
    chatTemplateFile: typeof (r.chat_template ?? r.chatTemplate) === 'string' ? String(r.chat_template ?? r.chatTemplate) : null,
    generationConfig: obj(r.generation_config ?? r.generationConfig),
    modelId: typeof (r.model_id ?? r.modelId) === 'string' ? String(r.model_id ?? r.modelId) : undefined,
  };
}

// ── Reading the model side ───────────────────────────────────────────────────

/** Normalised quant method name for the support table. */
export function normalizeQuant(q: string | null | undefined): string | null {
  if (q == null) return null;
  const s = String(q).toLowerCase().replace(/-/g, '_');
  if (!s || s === 'none' || s === 'null') return null;
  if (/^fp8|fbgemm_fp8|^ptpc_fp8|^modelopt$/.test(s)) return 'fp8';
  if (/mxfp4/.test(s)) return 'mxfp4';
  if (/nvfp4|modelopt_fp4|fp4/.test(s)) return 'nvfp4';
  if (/^awq_marlin|^gptq_marlin|^marlin|machete/.test(s)) return 'marlin';
  if (/^awq/.test(s)) return 'awq';
  if (/^gptq/.test(s)) return 'gptq';
  if (/bitsandbytes|bnb/.test(s)) return 'bitsandbytes';
  if (/gguf/.test(s)) return 'gguf';
  if (/int8|w8a8|smoothquant/.test(s)) return 'int8';
  return s;
}

/**
 * NVIDIA ModelOpt's quant_algo -> the quant_method vLLM assigns it. ModelOpt
 * <= 0.29 writes `{producer: {name: "modelopt"}, quantization: {quant_algo,
 * kv_cache_quant_algo, exclude_modules}}` with no quant_method (vLLM
 * vllm/transformers_utils/model_arch_config_convertor.py
 * `_normalize_quantization_config`); later releases write quant_method
 * "modelopt" with quant_algo beside it, so the algo, not the method, says FP8
 * or NVFP4.
 */
const MODELOPT_METHOD: Record<string, string> = { FP8: 'modelopt', FP8_PER_CHANNEL_PER_TOKEN: 'modelopt', FP8_PB_WO: 'modelopt', NVFP4: 'modelopt_fp4' };

/**
 * The KV cache dtype vLLM resolves `--kv-cache-dtype auto` to for this
 * checkpoint, or null when auto stays the model dtype. Only ModelOpt
 * checkpoints carry one (vllm/utils/torch_utils.py
 * `get_kv_cache_quant_algo_string`, called from `resolve_kv_cache_dtype_string`
 * in EngineArgs): kv_cache_scheme or kv_cache_quant_algo, mapped fp8 ->
 * fp8_e4m3 and nvfp4 -> nvfp4; anything else falls back to auto.
 */
function modelOptKvDtype(qc: Record<string, unknown>, raw: string | null): string | null {
  if (!raw || !raw.toLowerCase().startsWith('modelopt')) return null;
  const inner = (qc.quantization && typeof qc.quantization === 'object' ? qc.quantization : qc) as Record<string, unknown>;
  let kv: unknown = inner.kv_cache_scheme ?? qc.kv_cache_scheme ?? inner.kv_cache_quant_algo ?? qc.kv_cache_quant_algo;
  if (kv && typeof kv === 'object') {
    const k = kv as { dynamic?: unknown; num_bits?: unknown; type?: unknown };
    kv = k.dynamic === false && k.num_bits === 8 && k.type === 'float' ? 'fp8' : k.num_bits === 4 && k.type === 'float' ? 'nvfp4' : null;
  }
  if (typeof kv !== 'string') return null;
  return ({ fp8: 'fp8_e4m3', nvfp4: 'nvfp4' } as Record<string, string>)[kv.toLowerCase()] ?? null;
}

/**
 * The checkpoint's own quant method, read the way vLLM reads it:
 * config.quantization_config, else compression_config (older
 * compressed-tensors), else the text config's. A ModelOpt checkpoint whose
 * quantization lives in hf_quant_config.json reaches here only if the caller
 * merged that file into quantization_config, as vLLM's get_config does
 * (vllm/transformers_utils/config.py: "ModelOpt 0.29.0 and before saves the
 * quantization config in a separate hf_quant_config.json"); `withHfQuantConfig`
 * does that merge.
 */
export function checkpointQuant(config: Record<string, unknown> | null | undefined): { method: string | null; raw: string | null; bits: number | null; blockN: number | null; store?: string | null; kvDtype?: string | null; declared?: string | null } {
  const qc = (config?.quantization_config ?? config?.compression_config ?? (config ? textConfigOf(config).quantization_config : null) ?? null) as Record<string, unknown> | null;
  if (!qc || typeof qc !== 'object') return { method: null, raw: null, bits: null, blockN: null };
  let raw = qc.quant_method != null ? String(qc.quant_method) : null;
  // quant_method as written: vLLM compares --quantization with this string, not with the scheme read from it.
  const declared = raw ? raw.toLowerCase() : null;
  const inner = (qc.quantization && typeof qc.quantization === 'object' ? qc.quantization : null) as Record<string, unknown> | null;
  const producer = (qc.producer && typeof qc.producer === 'object' ? (qc.producer as Record<string, unknown>).name : null);
  const algo = String((producer === 'modelopt' || (inner && 'modelopt_quant_config' in inner) ? inner?.quant_algo : (raw?.toLowerCase().startsWith('modelopt') ? qc.quant_algo ?? inner?.quant_algo : null)) ?? '').toUpperCase();
  if (algo && MODELOPT_METHOD[algo]) raw = MODELOPT_METHOD[algo];
  let bits = posInt(qc.bits) ?? posInt(qc.w_bit);
  // compressed-tensors names a format, not a method: read the weight scheme.
  if (raw === 'compressed-tensors') {
    const groups = (qc.config_groups ?? {}) as Record<string, { weights?: { num_bits?: number; type?: string } }>;
    const w = Object.values(groups)[0]?.weights;
    if (w?.num_bits === 8 && w.type === 'float') raw = 'fp8';
    else if (w?.num_bits === 4 && w.type === 'float') raw = 'nvfp4';
    else if (w?.num_bits === 8) raw = 'int8';
    else if (w?.num_bits === 4) { raw = 'gptq'; bits = 4; }
  }
  if (raw === 'bitsandbytes') bits = qc.load_in_8bit === true ? 8 : 4;
  const wbs = Array.isArray(qc.weight_block_size) ? (qc.weight_block_size as unknown[]).map(posInt) : null;
  // MiMo-V2.6: quant_method fp8 with store_dtype mxfp4 (the experts are stored as MXFP4 blocks).
  const store = qc.store_dtype != null ? normalizeQuant(String(qc.store_dtype)) : null;
  return { method: normalizeQuant(raw), raw, bits, blockN: wbs?.[0] ?? null, store, kvDtype: modelOptKvDtype(qc, raw), declared };
}

/**
 * config.json with hf_quant_config.json merged in as quantization_config when
 * config.json carries none, exactly as vLLM's get_config does
 * (vllm/transformers_utils/config.py). A config that already names its
 * quantization is returned unchanged.
 */
export function withHfQuantConfig(config: Record<string, unknown>, hfQuantConfig: unknown): Record<string, unknown> {
  if (config.quantization_config != null || !hfQuantConfig || typeof hfQuantConfig !== 'object') return config;
  return { ...config, quantization_config: hfQuantConfig };
}

const isMoe = (c: MLComponent) => /moe/i.test(c.type);
const isLmHead = (c: MLComponent, comps: MLComponent[]) => c.type === 'linear' && comps.filter(x => x.type === 'linear').pop() === c;

/** Parameter split: everything, the MoE expert weights, and the embedding + LM head (kept 16-bit by weight-only quant). */
function paramSplit(model: ModelArchitecture): { total: number; expert: number; edge: number } {
  let total = 0, expert = 0, edge = 0;
  const comps = model.components ?? [];
  for (const c of comps) {
    const p = estimateLayerParams(c.type, c.params as never, c.inputShape as number[] | undefined);
    total += p;
    if (isMoe(c)) expert += p;
    if (c.type === 'embedding' || isLmHead(c, comps)) edge += p;
  }
  return { total, expert, edge };
}

const DTYPE_BYTES: Record<string, number> = { bf16: 2, fp16: 2, fp32: 4 };
function normDtype(d: string | undefined | null): 'bf16' | 'fp16' | 'fp32' | 'auto' | null {
  if (d == null) return null;
  const s = String(d).toLowerCase();
  if (s === 'auto') return 'auto';
  if (/bfloat16|bf16/.test(s)) return 'bf16';
  if (/float16|half|fp16/.test(s)) return 'fp16';
  if (/float32|fp32|float$/.test(s)) return 'fp32';
  return null;
}

/** The GGUF quant type a file name or `repo:QUANT` names. */
export function ggufQuantOf(file: string | undefined): string | null {
  if (!file) return null;
  const s = file.toUpperCase();
  const keys = Object.keys(GGUF_BPW).sort((a, b) => b.length - a.length);
  for (const k of keys) {
    const re = new RegExp(`(^|[^A-Z0-9])${k.replace(/_/g, '[_-]')}([^A-Z0-9]|$)`);
    if (re.test(s)) return k;
  }
  return null;
}

/** max_position_embeddings as stated, before any rope scaling. */
function derivedMaxLenRaw(config: Record<string, unknown> | null | undefined): number | null {
  if (!config) return null;
  const c = textConfigOf(config);
  return posInt(c.max_position_embeddings) ?? posInt(c.n_positions) ?? null;
}

/**
 * How an engine turns max_position_embeddings plus rope_scaling into its derived maximum length.
 *   'vllm'        vLLM >= 0.30.0. `_get_and_verify_max_len` applies `factor` to max_position_embeddings
 *                 except for su / longrope / llama3 and the YaRN family (yarn, deepseek_yarn,
 *                 deepseek_llama_scaling; telechat3-yarn is normalised to yarn at load), which
 *                 "leave max_position_embeddings already scaled, as Transformers'
 *                 _compute_yarn_parameters assumes" (vllm-project/vllm#56446, c191787a68, first
 *                 tagged in v0.30.0). Gemma3 is skipped: "already scaled by RoPE scaling".
 *   'vllm-legacy' vLLM < 0.30.0. Same exclusions minus the YaRN family; exact "yarn" reset the base
 *                 to original_max_position_embeddings before multiplying, every other type
 *                 (deepseek_yarn included) multiplied max_position_embeddings by `factor`, which is
 *                 why sarvamai/sarvam-105b derived 5,242,880 there and 131,072 from v0.30.0.
 *   'sglang'      `get_context_length` (python/sglang/srt/utils/hf_transformers/common.py): factor 1
 *                 when rope_scaling carries original_max_position_embeddings or rope_type is llama3,
 *                 otherwise max_position_embeddings x factor.
 */
export type MaxLenRule = 'vllm' | 'vllm-legacy' | 'sglang';
const YARN_FAMILY = new Set(['yarn', 'deepseek_yarn', 'deepseek_llama_scaling', 'telechat3-yarn']);

/** The rule a given engine and release follows; llama.cpp and unknown engines read the model as the current vLLM does. */
export function maxLenRuleFor(engine: string | null | undefined, version: number[] | null | undefined): MaxLenRule {
  if (engine === 'sglang') return 'sglang';
  if (engine === 'vllm' && version && !vAtLeast(version, [0, 30, 0])) return 'vllm-legacy';
  return 'vllm';
}

/**
 * The engine's own derived maximum length. `scaledByFactor` says whether the rope factor moved it,
 * which decides what a fix can say: under a rule that leaves YaRN unscaled, raising the factor alone
 * does not raise the length, max_position_embeddings has to move with it.
 */
export function derivedMaxLen(config: Record<string, unknown> | null | undefined, ropeOverride?: Record<string, unknown>, maxPosOverride?: number, graphMax?: number | null, rule: MaxLenRule = 'vllm'): { len: number | null; native: number | null; rope: Record<string, unknown> | null; scaledByFactor: boolean } {
  const c = config ?? {};
  const native = maxPosOverride ?? posInt(c.max_position_embeddings) ?? posInt(c.n_positions) ?? posInt(c.max_seq_len) ?? posInt(c.seq_length) ?? graphMax ?? null;
  const rope = (ropeOverride ?? (c.rope_scaling && typeof c.rope_scaling === 'object' ? c.rope_scaling : null)) as Record<string, unknown> | null;
  if (native == null) return { len: null, native: null, rope, scaledByFactor: false };
  if (!rope) return { len: native, native, rope: null, scaledByFactor: false };
  const unscaled = { len: native, native, rope, scaledByFactor: false };
  const type = String(rope.rope_type ?? rope.type ?? '').toLowerCase();
  const factor = num(rope.factor);
  if (rule === 'sglang') {
    if (!factor || rope.original_max_position_embeddings != null || type === 'llama3') return unscaled;
    return { len: Math.floor(native * factor), native, rope, scaledByFactor: true };
  }
  if (!factor || ['llama3', 'longrope', 'su', 'mrope', 'default'].includes(type)) return unscaled;
  if (!ropeOverride && /gemma3/.test(String(c.model_type ?? ''))) return unscaled;
  if (rule === 'vllm' && YARN_FAMILY.has(type)) return unscaled;
  const base = type === 'yarn' ? (posInt(rope.original_max_position_embeddings) ?? native) : native;
  return { len: Math.floor(base * factor), native, rope, scaledByFactor: true };
}

function chatTemplateOf(side: ServeModelSide): string | null {
  if (typeof side.chatTemplateFile === 'string' && side.chatTemplateFile.trim()) return side.chatTemplateFile;
  const t = side.tokenizerConfig?.chat_template;
  if (typeof t === 'string') return t;
  if (Array.isArray(t)) {
    const d = (t as Array<{ name?: string; template?: string }>).find(x => x.name === 'default') ?? (t as Array<{ template?: string }>)[0];
    return typeof d?.template === 'string' ? d.template : null;
  }
  return null;
}

/** A short stable hash, so a template change can be named without printing it. */
export function templateHash(s: string): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193); }
  return (h >>> 0).toString(16).padStart(8, '0');
}

// ── Engine arithmetic, ported from the engines' own source ──────────────────
//
// Every function in this block reproduces a formula an engine runs at startup.
// Each names the upstream file and the commit it was read at; the engines are
// Apache-2.0 (vLLM, SGLang, TensorRT-LLM) or MIT (llama.cpp), and only the
// arithmetic is carried over. What an engine MEASURES rather than computes
// (vLLM's activation peak, CUDA graph pool, NCCL buffers) is estimated here and
// labelled as an estimate wherever it is printed.

const VLLM_SRC = 'vllm-project/vllm@83c9a547bf';
const SGLANG_SRC = 'sgl-project/sglang@80914b7c9b';
const TRTLLM_SRC = 'NVIDIA/TensorRT-LLM@8e4f13322e';
const LLAMACPP_SRC = 'ggml-org/llama.cpp@547208dca';
const cdiv = (a: number, b: number) => Math.ceil(a / b);
const GiB = 1024 ** 3;

/**
 * nvidia-smi `memory.total` (MiB) per card, which is what SGLang's
 * `get_device_memory_capacity` reads to choose its tier defaults and its
 * `mem_fraction_static`. Values as nvidia-smi reports them for the common SKU;
 * `approx` marks a figure not confirmed against a log.
 */
export const CARD_NVSMI_MIB: Record<string, { mib: number; approx?: boolean }> = {
  'b200': { mib: 183359, approx: true }, 'h200': { mib: 143771 }, 'h100-sxm': { mib: 81559 },
  'a100-80g': { mib: 81920 }, 'a100-40g': { mib: 40960 }, 'l40s': { mib: 46068 }, 'l4': { mib: 23034 },
  'a10g': { mib: 23028 }, 't4': { mib: 15360 }, 'v100': { mib: 16384, approx: true },
  'rtx-4090': { mib: 24564 }, 'rtx-3090': { mib: 24576 },
  'a40': { mib: 46068, approx: true }, 'gh200-96g': { mib: 97871, approx: true }, 'gh200-144g': { mib: 146831, approx: true },
  'rtx-pro-6000': { mib: 97887, approx: true },
};

/**
 * What PyTorch reports as the card's total (`torch.cuda.mem_get_info()[1]`),
 * the figure vLLM multiplies by --gpu-memory-utilization. Logged values where a
 * public log carries one; otherwise nvidia-smi minus the 469 MiB the H100 shows
 * between the two (marked `derived`).
 */
export const CARD_TORCH_TOTAL_GIB: Record<string, { gib: number; source: string }> = {
  'h100-sxm': { gib: 79.19, source: 'vLLM log, llm-d-planner accuracy report (H100-80GB "physical 79.19 GiB")' },
  'a100-80g': { gib: 79.15, source: 'vLLM log "total_gpu_memory (79.15GiB)" on A100-SXM4-80GB (github.com/vllm-project/vllm/issues/18446)' },
};
const TORCH_GAP_MIB = 81559 - 79.19 * 1024;
export function cardTotalGiB(cardId: string, nominalGb: number): { gib: number; source: string } {
  const at = /@(\d+(?:\.\d+)?)$/.exec(cardId);
  if (at) return { gib: Number(at[1]), source: 'given by --gpu-mem' };
  const t = CARD_TORCH_TOTAL_GIB[cardId];
  if (t) return t;
  const n = CARD_NVSMI_MIB[cardId];
  if (n) return { gib: Math.round(((n.mib - TORCH_GAP_MIB) / 1024) * 100) / 100, source: `derived: nvidia-smi ${n.mib} MiB less the ${Math.round(TORCH_GAP_MIB)} MiB gap measured on H100` };
  return { gib: Math.round(nominalGb * 0.9899 * 100) / 100, source: 'derived: nominal GB x 0.9899 (the H100 ratio)' };
}

/** The class a tokenizer_config.json's auto_map loads from the repository's own Python, or null. */
export function pythonTokenizerOf(tok: unknown): string | null {
  const m = (tok as { auto_map?: { AutoTokenizer?: unknown } } | null | undefined)?.auto_map?.AutoTokenizer;
  const first = Array.isArray(m) ? m.find((x) => typeof x === 'string') : m;
  return typeof first === 'string' && first.includes('.') ? first : null;
}

/** A version string to a comparable tuple; null when unreadable. */
export function readEngineVersion(v: unknown): number[] | null {
  const m = /^\s*v?(\d+)\.(\d+)(?:\.(\d+))?/.exec(String(v ?? ''));
  return m ? [Number(m[1]), Number(m[2]), Number(m[3] ?? 0)] : null;
}
const vAtLeast = (v: number[], w: number[]) => { for (let i = 0; i < 3; i++) { if ((v[i] ?? 0) !== w[i]) return (v[i] ?? 0) > w[i]; } return true; };

/**
 * The vLLM and SGLang releases whose defaults are assumed when none is given: the newest ones the tables were
 * read from (pass --vllm-version / --sglang-version for an older engine). From 0.34 vLLM sizes the KV cache
 * after warmup, so for an unstated version the memory figure is the pre-0.34 sizing, reported as a floor with
 * `kv-sized-after-warmup` (info). Moving these moves config-env reference answers: run
 * `npm run build:config-env-tasks` in the same change.
 */
export const ASSUMED_VLLM_VERSION = '0.36.0';
export const ASSUMED_SGLANG_VERSION = '1.0.1';

/**
 * vLLM defaults that changed between releases, read from the release tags:
 *   gpu_memory_utilization 0.9 -> 0.92 and CUDA graph memory subtracted from
 *   the KV budget (VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS 0 -> 1) both ship in
 *   v0.20.0 (commit 96a85c5750, #38284; its log line says "default since
 *   v0.21.0", the v0.20.0 tag already carries both);
 *   sliding-window and chunked-local layers hold max_concurrent_batches x
 *   max_num_batched_tokens in flight from v0.26.0 (cd0de48d08, #47728), and
 *   async scheduling makes that 2 batches at PP 1;
 *   "GPU KV cache size: N tokens" prints max_concurrency x max_model_len from
 *   v0.21.0 (#41069), and num_blocks // groups x block_size before it;
 *   v0.34.0 changes how the KV cache is sized, and the estimate here does not
 *   follow it yet: the "extensible KV cache" is on by default on CUDA and ROCm
 *   (#56492, merged 2026-11-02), the cache is committed after CUDA graph capture
 *   and warmup from the memory actually free, less a measured reserve and a
 *   margin, and gpu_memory_utilization then defaults to 1.0
 *   (config/cache.py resolved_gpu_memory_utilization: explicit value, else 1.0
 *   with the extensible cache, else 0.92). The pull request reports 4 to 10% more
 *   KV tokens than the 0.92 default on eight models on GB200, and 1 to 4% fewer
 *   at an explicit 0.92. `extensibleKv` marks those versions so the report can
 *   say its figure is the earlier estimate;
 *   the default --block-size is 64 from v0.34.0 (#63231, CacheConfig
 *   DEFAULT_BLOCK_SIZE), 16 before it.
 */
export function vllmVersionDefaults(version: number[], card: { id: string; memoryGB: number }, pp: number): {
  gpuMemoryUtilization: number; cudaGraphsCounted: boolean; maxNumBatchedTokens: number; maxNumSeqs: number; inFlightBatches: number; printsTokensAs: 'blocks' | 'concurrency';
  /** From v0.15.0 prefix caching on a hybrid whose class lacks Mamba prefix-caching support sets mamba_cache_mode "align" (models/config.py MambaModelConfig). */
  linearRecurrentAlign: boolean;
  /** From v0.34.0 the KV cache is sized after warmup from measured memory unless the launch opts out; the estimate here is still the earlier one. */
  extensibleKv: boolean;
  /** The default --block-size where the release fixes one (64 from v0.34.0); null where it follows the attention layout. */
  defaultBlockSize: number | null;
} {
  const v20 = vAtLeast(version, [0, 20, 0]);
  const v26 = vAtLeast(version, [0, 26, 0]);
  // arg_utils.py get_batch_defaults (OPENAI_API_SERVER): >= 160 GiB 16384 / 1024 (newer releases),
  // >= 70 GiB and not an A100 8192 / 1024, otherwise 2048 / 256.
  const totalGib = cardTotalGiB(card.id, card.memoryGB).gib;
  const big = totalGib >= 70 && !/a100/.test(card.id);
  const huge = totalGib >= 160 && vAtLeast(version, [0, 26, 0]);
  return {
    gpuMemoryUtilization: v20 ? 0.92 : 0.9,
    cudaGraphsCounted: v20,
    maxNumBatchedTokens: huge ? 16384 : big ? 8192 : 2048,
    maxNumSeqs: big || huge ? 1024 : 256,
    inFlightBatches: v26 ? (pp > 1 ? pp : 2) : 1,
    printsTokensAs: vAtLeast(version, [0, 21, 0]) ? 'concurrency' : 'blocks',
    linearRecurrentAlign: vAtLeast(version, [0, 15, 0]),
    extensibleKv: vAtLeast(version, [0, 34, 0]),
    defaultBlockSize: vAtLeast(version, [0, 34, 0]) ? 64 : null,
  };
}

// ── KV cache layers, per attention type (vLLM kv_cache_interface.py) ───────────

export type KvLayerKind = 'full' | 'sliding' | 'chunked' | 'mla' | 'mamba' | 'cross';
export interface KvLayer {
  kind: KvLayerKind;
  /** Bytes one token occupies in this layer on ONE rank (attention kinds). */
  bytesPerToken: number;
  /** Sliding window or attention chunk, tokens. */
  window?: number;
  /** Mamba / linear-attention state of one sequence on one rank, bytes. */
  stateBytes?: number;
  /** Cross attention: encoder tokens held per request. */
  encoderLen?: number;
  /** Compressed full-length cache: one stored record per this many tokens (DeepSeek-V4.1 `compress_ratios`, MLAAttentionSpec.tokens_per_state). */
  tokensPerState?: number;
}
export interface KvLayout {
  layers: KvLayer[];
  /** One sentence per decision made reading the config, for the report. */
  notes: string[];
  /** KV heads per rank after TP (attention layers), and whether they are replicated. */
  kvHeadsPerRank: number | null;
  replicated: boolean;
  /**
   * Recurrent layers whose model class supports vLLM's Mamba prefix caching
   * ('mamba': Mamba, Mamba-2, Jamba, Nemotron-H, Falcon-H1, Granite hybrid,
   * Zamba2) or not ('linear': Gated DeltaNet, KDA). Null without recurrent layers.
   */
  recurrentFamily: 'mamba' | 'linear' | null;
}

/** The text tower of a multimodal config, or the config itself. */
export function textConfigOf(c: Record<string, unknown>): Record<string, unknown> {
  if (posInt(c.num_hidden_layers) != null || posInt(c.n_layer) != null || posInt(c.num_layers) != null || posInt(c.decoder_layers) != null) return c;
  for (const k of ['text_config', 'llm_config', 'language_config', 'text_model_config']) {
    const t = c[k];
    if (t && typeof t === 'object') return t as Record<string, unknown>;
  }
  const th = c.thinker_config as Record<string, unknown> | undefined;
  if (th?.text_config && typeof th.text_config === 'object') return th.text_config as Record<string, unknown>;
  return c;
}

const DTYPE_BYTES_OF = (s: unknown, fallback: number) => {
  const t = String(s ?? '').toLowerCase();
  if (/float32|fp32/.test(t)) return 4;
  if (/bfloat16|float16|bf16|fp16|half/.test(t)) return 2;
  return fallback;
};

/**
 * Classify every decoder layer from config.json the way vLLM builds its
 * KVCacheSpec per layer, and size it per rank:
 *   full / sliding / chunked: num_kv_heads_per_rank x (head_size + head_size_v) x dtype
 *     (AttentionSpec.page_size_bytes / block_size), with
 *     num_kv_heads_per_rank = max(1, num_kv_heads // tp): KV heads replicate
 *     once TP passes them, the same rule as TensorRT-LLM's
 *     `max(tp_size, num_key_value_heads)` (tensorrt_llm/bench/tuning/heuristics.py);
 *   mla: one latent of kv_lora_rank + qk_rope_head_dim per token, head_size_v 0,
 *     not split by TP (MLAAttentionSpec);
 *   mamba: the fixed state shapes of MambaStateShapeCalculator
 *     (mamba1, mamba2, gated delta net), split by TP;
 *   cross: encoder tokens per request (CrossAttentionSpec).
 * Returns null when the config has no layer count or head geometry.
 */
export function kvLayoutFromConfig(
  config: Record<string, unknown>,
  opts: { tp: number; kvBytes: number; modelBytes: number },
): KvLayout | null {
  const top = config;
  const c = textConfigOf(config);
  const notes: string[] = [];
  const mt = String(top.model_type ?? c.model_type ?? '').toLowerCase();
  const tp = Math.max(1, opts.tp);
  const n = posInt(c.num_hidden_layers) ?? posInt(c.n_layer) ?? posInt(c.num_layers) ?? posInt(c.decoder_layers);
  if (n == null) return null;
  const hidden = posInt(c.hidden_size) ?? posInt(c.d_model) ?? posInt(c.n_embd);
  const heads = posInt(c.num_attention_heads) ?? posInt(c.n_head) ?? posInt(c.decoder_attention_heads);
  const kvHeads = posInt(c.num_key_value_heads) ?? (c.multi_query === true ? 1 : null) ?? posInt(c.num_kv_heads) ?? heads;
  const headDim = posInt(c.head_dim) ?? (hidden && heads ? hidden / heads : null);
  const kvRank = kvHeads != null ? Math.max(1, Math.floor(kvHeads / tp)) : null;
  const replicated = kvHeads != null && tp > kvHeads;
  const attnBytes = kvRank != null && headDim != null ? kvRank * headDim * 2 * opts.kvBytes : null;

  // DeepSeek-V4.1 (vllm/models/deepseek_v41/attention.py): every backbone layer
  // keeps a sliding-window record of head_dim values (one KV head, not split by
  // TP); compress_ratios[i] is 0 (sliding only), 1 (a full-length compressed
  // cache) or 2 (one record per 2 tokens), and only kv_source_layer_ids own that
  // cache (the rest read the source below them); index_source_layer_ids own an
  // fp8 indexer key cache of index_head_dim + 4 bytes per 128 per record.
  // MTP layers past num_hidden_layers load only with speculative decoding.
  if (Array.isArray(c.compress_ratios) && posInt(c.sliding_window) != null && headDim != null) {
    const ratios = (c.compress_ratios as unknown[]).map(x => Number(x) || 0);
    const swin = posInt(c.sliding_window)!;
    const rec = headDim * opts.kvBytes;
    const sources = new Set(Array.isArray(c.kv_source_layer_ids) ? (c.kv_source_layer_ids as unknown[]).map(Number) : []);
    const idxSources = new Set(Array.isArray(c.index_source_layer_ids) ? (c.index_source_layer_ids as unknown[]).map(Number) : []);
    const idxDim = posInt(c.index_head_dim);
    const idxRec = idxDim != null ? idxDim + Math.floor(idxDim / 128) * 4 : null;
    const out: KvLayer[] = [];
    for (let i = 0; i < n; i++) {
      out.push({ kind: 'sliding', bytesPerToken: rec, window: swin });
      const r = ratios[i] ?? 0;
      if (r > 0 && sources.has(i)) out.push({ kind: 'mla', bytesPerToken: rec, tokensPerState: r });
      if (r > 0 && idxSources.has(i) && idxRec != null) out.push({ kind: 'mla', bytesPerToken: idxRec, tokensPerState: r });
    }
    const comp = out.filter(l => l.kind === 'mla');
    notes.push(`${mt}: ${n} sliding-window records (window ${swin}, ${headDim} values, one KV head on every rank) plus ${comp.length} compressed full-length caches on the kv / index source layers (compress ratios ${[...new Set(comp.map(l => l.tokensPerState))].join(', ')}); packed record widths and page alignment are not modelled (${VLLM_SRC.split('@')[0]} vllm/models/deepseek_v41/attention.py)`);
    return { layers: out, notes, kvHeadsPerRank: 1, replicated: false, recurrentFamily: null };
  }

  // MLA (DeepSeek V2 / V3, Kimi K2): one latent per token, not split by TP.
  const kvLora = posInt(c.kv_lora_rank);
  const rope = posInt(c.qk_rope_head_dim);
  const mlaBytes = kvLora != null ? (kvLora + (rope ?? 0)) * opts.kvBytes : null;
  if (kvLora != null) notes.push(`MLA: ${kvLora} + ${rope ?? 0} latent values per token per layer, the same on every TP rank (${VLLM_SRC} MLAAttentionSpec, head_size_v = 0)`);

  // Recurrent state per layer per rank.
  const ssmBytes = DTYPE_BYTES_OF(c.mamba_ssm_cache_dtype, opts.modelBytes);
  const mambaState = (): number | null => {
    const conv = posInt(c.conv_kernel) ?? posInt(c.mamba_d_conv) ?? posInt(c.d_conv) ?? posInt(c.linear_conv_kernel_dim) ?? 4;
    // Kimi Delta Attention: kda_state_shape (conv over q, k, v projections; one head_dim x head_dim state per head).
    const kda = c.linear_attn_config as Record<string, unknown> | undefined;
    if (kda && posInt(kda.num_heads) && posInt(kda.head_dim)) {
      const h = posInt(kda.num_heads)!, d = posInt(kda.head_dim)!, k = posInt(kda.short_conv_kernel_size) ?? 4;
      return ((3 * h * d) / tp) * (k - 1) * opts.modelBytes + (h / tp) * d * d * ssmBytes;
    }
    // Gated DeltaNet (Qwen3-Next): gated_delta_net_state_shape.
    const nk = posInt(c.linear_num_key_heads), nv = posInt(c.linear_num_value_heads);
    const hk = posInt(c.linear_key_head_dim), hv = posInt(c.linear_value_head_dim);
    if (nk && nv && hk && hv) {
      const convDim = hk * nk * 2 + hv * nv;
      return (convDim / tp) * (conv - 1) * opts.modelBytes + (nv / tp) * hv * hk * ssmBytes;
    }
    const nh = posInt(c.mamba_num_heads) ?? posInt(c.mamba_n_heads) ?? (/mamba2|nemotron_h/.test(mt) ? posInt(c.num_heads) : null);
    const hd = posInt(c.mamba_head_dim) ?? posInt(c.mamba_d_head) ?? (/mamba2/.test(mt) ? posInt(c.head_dim) : null);
    const state = posInt(c.ssm_state_size) ?? posInt(c.mamba_d_state) ?? posInt(c.state_size) ?? posInt(c.d_state);
    if (nh && hd && state) {
      // mamba2_state_shape: groups extended so every head's group lands on its rank.
      let ng = posInt(c.n_groups) ?? posInt(c.mamba_n_groups) ?? 1;
      if (ng % tp !== 0) ng = ng + (tp - ng);
      const inter = nh * hd;
      return ((inter + 2 * ng * state) / tp) * (conv - 1) * opts.modelBytes + (nh / tp) * hd * state * ssmBytes;
    }
    // mamba1_state_shape (Jamba, Falcon-Mamba, Mamba).
    const expand = num(c.mamba_expand) ?? num(c.expand) ?? 2;
    const inter = posInt(c.intermediate_size) && /^(falcon_)?mamba$/.test(mt) ? posInt(c.intermediate_size)! : (hidden ? hidden * expand : null);
    if (inter && state) return (inter / tp) * (conv - 1) * opts.modelBytes + (inter / tp) * state * ssmBytes;
    return null;
  };

  // Which layers are which.
  type K = 'attn' | 'sliding' | 'chunked' | 'mamba' | 'cross' | 'none';
  let kinds: K[] | null = null;
  const lt = Array.isArray(c.layer_types) ? (c.layer_types as unknown[]).map(x => String(x).toLowerCase()) : null;
  const sw = posInt(c.sliding_window) ?? posInt(c.attention_window);
  const pattern = typeof c.hybrid_override_pattern === 'string' ? c.hybrid_override_pattern : null;
  const blockTypes = Array.isArray(c.layers_block_type) ? (c.layers_block_type as unknown[]).map(x => String(x).toLowerCase()) : null;
  if (pattern) {
    kinds = [...pattern].map(ch => (ch === 'M' ? 'mamba' : ch === '*' ? 'attn' : 'none'));
    notes.push(`hybrid_override_pattern: ${kinds.filter(k => k === 'mamba').length} Mamba-2 layers, ${kinds.filter(k => k === 'attn').length} attention layers, the rest MLP / MoE with no cache`);
  } else if (blockTypes) {
    kinds = blockTypes.map(t => (/mamba|linear/.test(t) ? 'mamba' : /attention/.test(t) ? 'attn' : 'none'));
  } else if (lt) {
    kinds = lt.map(t => (/linear|mamba|kda|deltanet/.test(t) ? 'mamba' : /sliding/.test(t) ? 'sliding' : /chunk/.test(t) ? 'chunked' : /attention|full/.test(t) ? 'attn' : 'none'));
  } else if (c.linear_attn_config && Array.isArray((c.linear_attn_config as Record<string, unknown>).kda_layers)) {
    // Kimi Linear: kda_layers lists 1-indexed linear layers (is_kda_layer), the rest are MLA.
    const kdaSet = new Set(((c.linear_attn_config as Record<string, unknown>).kda_layers as unknown[]).map(Number));
    kinds = Array.from({ length: n }, (_, i) => (kdaSet.has(i + 1) ? 'mamba' : 'attn'));
  } else if (posInt(c.full_attention_interval) != null && posInt(c.linear_num_value_heads) != null) {
    // Qwen3-Next without layer_types: every full_attention_interval-th layer is full attention, the rest Gated DeltaNet.
    const k = posInt(c.full_attention_interval)!;
    kinds = Array.from({ length: n }, (_, i) => ((i + 1) % k === 0 ? 'attn' : 'mamba'));
  } else if (posInt(c.attn_layer_period) != null) {
    const per = posInt(c.attn_layer_period)!, off = num(c.attn_layer_offset) ?? 0;
    kinds = Array.from({ length: n }, (_, i) => (i % per === off ? 'attn' : 'mamba'));
  } else if (/^(mamba|mamba2|falcon_mamba)$/.test(mt)) {
    kinds = Array.from({ length: n }, () => 'mamba');
  } else if (/^gemma2$|cost_wise_gemma/.test(mt) && sw) {
    // HF Gemma2: even layers slide.
    kinds = Array.from({ length: n }, (_, i) => (i % 2 === 0 ? 'sliding' : 'attn'));
  } else if (/^gemma3/.test(mt) && sw) {
    const p = posInt(c.sliding_window_pattern) ?? 6;
    kinds = Array.from({ length: n }, (_, i) => ((i + 1) % p ? 'sliding' : 'attn'));
  } else if (posInt(c.attention_chunk_size) != null) {
    // Llama 4: RoPE layers use chunked local attention, NoPE layers are global.
    const nr = Array.isArray(c.no_rope_layers) ? (c.no_rope_layers as unknown[]) : null;
    const interval = posInt(c.no_rope_layer_interval) ?? 4;
    kinds = Array.from({ length: n }, (_, i) => ((nr ? Number(nr[i]) !== 0 : (i + 1) % interval !== 0) ? 'chunked' : 'attn'));
  } else if (sw && c.use_sliding_window !== false && !/qwen2|qwen3/.test(mt)) {
    kinds = Array.from({ length: n }, () => 'sliding');
  } else if (sw && c.use_sliding_window === true) {
    const mw = posInt(c.max_window_layers) ?? 0;
    kinds = Array.from({ length: n }, (_, i) => (i >= mw ? 'sliding' : 'attn'));
  } else {
    kinds = Array.from({ length: n }, () => 'attn');
  }
  // Cross attention: mllama's text tower lists its cross layers; Whisper's decoder has one per layer.
  if (Array.isArray(c.cross_attention_layers)) {
    const cross = new Set((c.cross_attention_layers as unknown[]).map(Number));
    kinds = kinds.map((k, i) => (cross.has(i) ? 'cross' : k));
  }
  const whisper = /whisper/.test(mt);

  const layers: KvLayer[] = [];
  const chunk = posInt(c.attention_chunk_size);
  const visionTokens = (() => {
    const v = (top.vision_config ?? {}) as Record<string, unknown>;
    const img = posInt(v.image_size), patch = posInt(v.patch_size), tiles = posInt(v.max_num_tiles);
    return img && patch ? ((img / patch) ** 2 + 1) * (tiles ?? 1) : null;
  })();
  for (const k of kinds) {
    if (k === 'none') continue;
    if (k === 'mamba') {
      const s = mambaState();
      if (s == null) { notes.push('a recurrent layer whose state size the config does not give: counted as 0'); continue; }
      layers.push({ kind: 'mamba', bytesPerToken: 0, stateBytes: s });
      continue;
    }
    if (mlaBytes != null) { layers.push({ kind: 'mla', bytesPerToken: mlaBytes }); continue; }
    if (attnBytes == null) return null;
    if (k === 'cross') { layers.push({ kind: 'cross', bytesPerToken: attnBytes, encoderLen: visionTokens ?? 6404 }); continue; }
    if (k === 'sliding' && sw) { layers.push({ kind: 'sliding', bytesPerToken: attnBytes, window: sw }); continue; }
    if (k === 'chunked' && chunk) { layers.push({ kind: 'chunked', bytesPerToken: attnBytes, window: chunk }); continue; }
    layers.push({ kind: 'full', bytesPerToken: attnBytes });
    if (whisper) layers.push({ kind: 'cross', bytesPerToken: attnBytes, encoderLen: posInt(c.max_source_positions) ?? 1500 });
  }
  const count = (k: KvLayerKind) => layers.filter(l => l.kind === k).length;
  if (count('sliding')) notes.push(`${count('sliding')} sliding-window layers (window ${sw}): each holds at most the window plus the tokens in flight, not the whole sequence (${VLLM_SRC} SlidingWindowSpec)`);
  if (count('chunked')) notes.push(`${count('chunked')} chunked-local layers (chunk ${chunk}): each holds one chunk plus the tokens in flight (ChunkedLocalAttentionSpec)`);
  if (count('mamba')) notes.push(`${count('mamba')} recurrent layers: a fixed state per sequence, not per token (MambaSpec)`);
  if (count('cross')) notes.push(`${count('cross')} cross-attention layers: vLLM reserves max_num_encoder_input_tokens (default: max_num_batched_tokens) of encoder cache per request, not decoder tokens (CrossAttentionSpec)`);
  if (replicated && mlaBytes == null) notes.push(`TP ${tp} is past ${kvHeads} KV heads: each rank holds 1 full KV head, so KV per GPU stops shrinking at TP ${kvHeads} (vLLM max(1, kv_heads // tp); ${TRTLLM_SRC} heuristics.py max(tp_size, num_key_value_heads))`);
  if (/deepseek_v32|deepseek_v4|kimi_linear|minimax_m[23]/.test(mt)) notes.push(`${mt}: sparse-attention indexer or compressed caches are not modelled; KV here is the dense part only`);
  const linear = posInt(c.linear_num_value_heads) != null || (lt ?? []).some(x => /linear|kda|deltanet/.test(x)) || c.linear_attn_config != null;
  return { layers, notes, kvHeadsPerRank: mlaBytes != null ? 1 : kvRank, replicated: replicated && mlaBytes == null, recurrentFamily: count('mamba') ? (linear ? 'linear' : 'mamba') : null };
}

/** Sum of attention bytes per token across layers that grow with context (for "KV bytes per token"). */
export const kvBytesPerTokenOf = (l: KvLayout) => l.layers.reduce((s, x) => s + (x.kind === 'mamba' || x.kind === 'cross' ? 0 : x.bytesPerToken / (x.tokensPerState ?? 1)), 0);

export interface VllmKvCapacity {
  blockSize: number;
  /** Pages of one block across the layers of one group: bytes the pool spends per block id. */
  bytesPerBlock: number;
  numBlocks: number;
  groups: Array<{ kind: KvLayerKind; layers: number; blocksPerRequest: number }>;
  blocksPerRequest: number;
  maxConcurrency: number;
  /** What vLLM prints as "GPU KV cache size: N tokens" for the version assumed. */
  printedTokens: number;
  /** num_blocks x block_size: tokens the pool holds at one layer group's rate. */
  poolTokens: number;
}

/**
 * vLLM's KV pool for a given byte budget on one rank, as kv_cache_planning.py
 * builds it (`_get_kv_cache_groups_uniform_page_size`, `get_kv_cache_config_from_groups`)
 * and kv_cache_utils.py reports it (`get_max_concurrency_for_kv_cache_config`):
 *   layers are bucketed by spec; group size = the smallest bucket (the largest
 *   when it is under 1.5x the smallest); every group spends group_size pages per
 *   block id; num_blocks = budget // (group_size x page); a request at
 *   max_model_len needs, per group, cdiv(max_memory_usage_bytes, page) blocks;
 *   concurrency = num_blocks / their sum.
 * Hybrid attention + Mamba: the attention block size is raised until one
 * attention page holds a Mamba state (platforms/interface.py, kernel alignment 16).
 */
export function vllmKvCapacity(
  layout: KvLayout,
  o: { budgetBytes: number; maxModelLen: number; blockSize?: number; inFlightTokens: number; printsTokensAs: 'blocks' | 'concurrency'; encoderTokens?: number; mambaAlign?: boolean },
): VllmKvCapacity | null {
  const L = layout.layers;
  if (!L.length) return null;
  if (L.some(l => l.tokensPerState != null)) return mixedPageCapacity(L, o);
  const attn = L.find(l => l.kind !== 'mamba');
  const mambaState = Math.max(0, ...L.filter(l => l.kind === 'mamba').map(l => l.stateBytes ?? 0));
  let bs = o.blockSize ?? (L.some(l => l.kind === 'mla') ? 64 : 16);
  if (attn && mambaState > 0) {
    const align = Math.max(16, bs);
    bs = Math.max(bs, align * cdiv(mambaState, align * attn.bytesPerToken));
  }
  const page = attn ? bs * attn.bytesPerToken : mambaState;
  if (!(page > 0)) return null;
  const key = (l: KvLayer) => `${l.kind}:${l.window ?? ''}:${l.encoderLen ?? ''}`;
  const buckets = new Map<string, KvLayer[]>();
  for (const l of L) { const k = key(l); if (!buckets.has(k)) buckets.set(k, []); buckets.get(k)!.push(l); }
  const sizes = [...buckets.values()].map(b => b.length);
  const minN = Math.min(...sizes), maxN = Math.max(...sizes);
  const groupSize = buckets.size === 1 ? maxN : maxN < minN * 1.5 ? maxN : minN;
  const bytesPerBlock = groupSize * page;
  const numBlocks = Math.max(0, Math.floor(o.budgetBytes / bytesPerBlock));
  const groups: VllmKvCapacity['groups'] = [];
  let perReq = 0;
  for (const b of buckets.values()) {
    const spec = b[0];
    const nGroups = cdiv(b.length, groupSize);
    let blocks: number;
    // MambaSpec.max_memory_usage_bytes: 2 pages in mamba_cache_mode "align", 1 otherwise (no speculative blocks).
    if (spec.kind === 'mamba') blocks = o.mambaAlign ? 2 : 1;
    else if (spec.kind === 'sliding') blocks = cdiv(Math.min((spec.window ?? 0) - 1 + o.inFlightTokens, o.maxModelLen), bs) + 1;
    else if (spec.kind === 'chunked') blocks = cdiv(Math.min((spec.window ?? 0) + o.inFlightTokens, o.maxModelLen), bs);
    // CrossAttentionSpec sizes by scheduler_config.max_num_encoder_input_tokens, which defaults to max_num_batched_tokens.
    else if (spec.kind === 'cross') blocks = cdiv(o.encoderTokens ?? spec.encoderLen ?? 0, bs);
    else blocks = cdiv(o.maxModelLen, bs);
    groups.push({ kind: spec.kind, layers: b.length, blocksPerRequest: blocks * nGroups });
    perReq += blocks * nGroups;
  }
  const maxConcurrency = perReq > 0 ? numBlocks / perReq : 0;
  const nGroupsTotal = groups.reduce((s, g) => s + cdiv(g.layers, groupSize), 0);
  const printedTokens = o.printsTokensAs === 'concurrency'
    ? Math.floor(maxConcurrency * o.maxModelLen)
    : Math.floor(numBlocks / nGroupsTotal) * bs;
  return { blockSize: bs, bytesPerBlock, numBlocks, groups, blocksPerRequest: perReq, maxConcurrency, printedTokens, poolTokens: numBlocks * bs };
}

/**
 * Layers whose pages differ in size (DeepSeek-V4.1's sliding records, compressed
 * caches and indexer keys). vLLM sizes these through its own allocator; here
 * each layer is sized at what one full-length request holds in it, and the
 * budget divided by the sum, so the token count is an estimate, not a port.
 */
function mixedPageCapacity(
  L: KvLayer[],
  o: { budgetBytes: number; maxModelLen: number; blockSize?: number; inFlightTokens: number; printsTokensAs: 'blocks' | 'concurrency' },
): VllmKvCapacity {
  const bs = o.blockSize ?? 64;
  const tokensHeld = (l: KvLayer) => l.kind === 'sliding'
    ? Math.min((l.window ?? 0) - 1 + o.inFlightTokens, o.maxModelLen)
    : cdiv(o.maxModelLen, l.tokensPerState ?? 1);
  const buckets = new Map<string, KvLayer[]>();
  for (const l of L) { const k = `${l.kind}:${l.tokensPerState ?? ''}:${l.bytesPerToken}`; if (!buckets.has(k)) buckets.set(k, []); buckets.get(k)!.push(l); }
  let perReqBytes = 0, perReqBlocks = 0, bytesPerBlock = 0;
  const groups: VllmKvCapacity['groups'] = [];
  for (const b of buckets.values()) {
    const blocks = cdiv(tokensHeld(b[0]), bs) + (b[0].kind === 'sliding' ? 1 : 0);
    perReqBytes += b.length * blocks * bs * b[0].bytesPerToken;
    perReqBlocks += blocks;
    bytesPerBlock += b.length * bs * b[0].bytesPerToken;
    groups.push({ kind: b[0].kind, layers: b.length, blocksPerRequest: blocks });
  }
  const maxConcurrency = perReqBytes > 0 ? o.budgetBytes / perReqBytes : 0;
  const numBlocks = Math.max(0, Math.floor(maxConcurrency * perReqBlocks));
  return { blockSize: bs, bytesPerBlock: perReqBlocks > 0 ? perReqBytes / perReqBlocks : bytesPerBlock, numBlocks, groups, blocksPerRequest: perReqBlocks, maxConcurrency,
    printedTokens: Math.floor(maxConcurrency * o.maxModelLen), poolTokens: Math.floor(maxConcurrency * o.maxModelLen) };
}

export interface ReserveTerm { what: string; gib: number; basis: string; measuredByEngine: boolean }

/**
 * The memory vLLM takes out of card x gpu_memory_utilization before the KV
 * cache, as `Worker.determine_available_memory` (v1/worker/gpu_worker.py)
 * composes it: weights + transient activation peak of the profile run + non-torch
 * growth (NCCL, custom all-reduce) + CUDA graph memory (from v0.20.0). vLLM
 * measures every term but the weights; the estimates here are:
 *   activation  the profile run's larger of the dummy sampler (min(max_num_seqs,
 *               max_num_batched_tokens) rows x vocab x 16 bytes, i.e. the fp32
 *               logits and the sampler's copies of them) and the forward pass at
 *               max_num_batched_tokens tokens (gate/up, activation and down
 *               outputs, or the fused-MoE intermediate caches);
 *   non-torch   0.27 GiB at TP 1, 0.07 GiB per rank with PP only, 2.1 GiB at TP >= 2:
 *               the means llm-d-planner measured on vLLM 0.19 / H100;
 *   CUDA graphs 1.04 GiB, the mean of the 0.51 to 1.85 GiB llm-d-planner observed.
 * The 16-byte sampler factor is fitted to llm-d-planner's measured activation of
 * eleven architectures on H100 (llama 1.89, qwen3 2.21, granite 0.75, phi-4 1.52,
 * gpt-oss 2.87 GiB, ...), so validating against those runs is in-sample.
 */
export function vllmNonKvReserve(
  config: Record<string, unknown> | null,
  o: { weightsGib: number; tp: number; pp: number; maxNumSeqs: number; maxNumBatchedTokens: number; cudaGraphsCounted: boolean; enforceEager: boolean; actBytes: number; nvlink?: boolean;
    /** The vision tower's profiling pass (vllmEncoderProfile), when the model has one. */
    encoder?: EncoderProfile | null;
    /** The CUDA graph term (vllmCudaGraphEstimate); when absent the old constant is used. */
    cudaGraph?: CudaGraphEstimate | null },
): ReserveTerm[] {
  const c = config ? textConfigOf(config) : {};
  const vocab = posInt(c.vocab_size) ?? posInt((config ?? {}).vocab_size) ?? 32000;
  const hidden = posInt(c.hidden_size) ?? 4096;
  const inter = posInt(c.intermediate_size) ?? hidden * 4;
  const moeInter = posInt(c.moe_intermediate_size) ?? (posInt(c.num_local_experts) || posInt(c.num_experts) ? inter : null);
  const topk = posInt(c.num_experts_per_tok) ?? posInt(c.num_experts_per_token) ?? posInt(c.moe_topk) ?? 2;
  const T = o.maxNumBatchedTokens;
  const rows = Math.min(o.maxNumSeqs, T);
  const sampler = rows * vocab * 16;
  const dense = T * (3 * inter / o.tp + 2 * hidden) * o.actBytes;
  const moe = moeInter != null ? T * topk * (3 * moeInter / o.tp + hidden) * o.actBytes : 0;
  // With PP the last stage still runs the sampler, and vLLM sizes every rank's pool to the smallest.
  const lmAct = Math.max(sampler, dense, moe) / GiB;
  // The encoder pass runs first; its outputs stay cached through the language model's dummy pass.
  const enc = o.encoder ?? null;
  const act = enc ? Math.max(enc.peakGib, enc.outputsGib + lmAct) : lmAct;
  // The 2.1 GiB at TP >= 2 is NCCL plus vLLM's custom all-reduce buffers, which need NVLink / P2P; two public
  // PCIe TP 4 logs (RTX 3090, A100 PCIe) leave only 0.1 to 0.3 GiB for activation and non-torch together.
  const multiGpu = o.tp >= 2 && o.nvlink !== false;
  const nonTorch = multiGpu ? 2.1 : o.pp > 1 ? 0.07 : 0.27;
  const terms: ReserveTerm[] = [
    { what: 'weights', gib: o.weightsGib, basis: 'computed from the config (vLLM reports it as "Model loading took")', measuredByEngine: false },
    { what: 'activation peak', gib: act, basis: `estimate: the profile run at ${T.toLocaleString('en-US')} batched tokens and ${rows} sampler rows (${sampler >= Math.max(dense, moe) ? `sampler, ${rows} x ${vocab.toLocaleString('en-US')} vocab x 16 bytes` : moe > dense ? 'fused-MoE intermediate caches' : 'MLP intermediates'})${enc ? `; vision tower: ${enc.items} x ${enc.tokensPerItem}-token image items, peak ${enc.peakGib.toFixed(2)} GiB, outputs ${enc.outputsGib.toFixed(2)} GiB held through the text pass (${enc.peakGib >= enc.outputsGib + lmAct ? 'the tower sets the peak' : 'the text pass sets the peak'})` : ''}; vLLM measures it`, measuredByEngine: true },
    { what: 'non-torch (NCCL, CUDA)', gib: nonTorch, basis: `estimate: ${o.tp >= 2 && !multiGpu ? 'TP on a card without NVLink: no custom all-reduce buffers, TP 1 figure used (from two public PCIe logs)' : `llm-d-planner's measured mean for ${multiGpu ? 'TP >= 2' : o.pp > 1 ? 'PP only' : 'TP 1'} on vLLM 0.19 / H100`}; vLLM measures it`, measuredByEngine: true },
  ];
  if (o.cudaGraphsCounted && !o.enforceEager) {
    const g = o.cudaGraph;
    if (g) terms.push({ what: 'CUDA graphs', gib: g.gib, basis: g.basis, measuredByEngine: true });
    else terms.push({ what: 'CUDA graphs', gib: 1.04, basis: 'estimate: mean of the 0.51 to 1.85 GiB llm-d-planner observed; vLLM >= 0.20 captures throwaway graphs and measures it', measuredByEngine: true });
  }
  return terms;
}

/**
 * vLLM's CUDA graph capture sizes, as `VllmConfig._set_cudagraph_sizes` computes
 * them (vllm/config/vllm.py), and the descriptors `CudagraphDispatcher` captures
 * for the default FULL_AND_PIECEWISE mode (vllm/v1/cudagraph_dispatcher.py):
 *   max size = min(max_num_seqs x decode query len x 2, 512; 1024 on a
 *              compute-capability-10 card from v0.28.0), then min(.., max_num_batched_tokens);
 *   sizes    = [1, 2, 4] + 8..248 step 8 + 256..max step 16, plus max_num_batched_tokens
 *              when it is under the max (v0.21.0+), plus max_num_seqs when it is under the
 *              max (v0.29.0+);
 *   PIECEWISE graphs at every size, FULL (uniform decode) graphs at the sizes from the
 *   decode query length up to max_num_seqs x decode query len.
 * An explicit cudagraph_capture_sizes (or max_cudagraph_capture_size) replaces the default.
 */
export interface CudaGraphSizes { piecewise: number[]; full: number[]; maxCaptureSize: number; mode: string; decodeQueryLen: number }
export function vllmCudaGraphSizes(
  version: number[],
  o: { maxNumSeqs: number; maxNumBatchedTokens: number; sm: number | null; numSpeculativeTokens?: number; captureSizes?: number[]; maxCaptureSize?: number; mode?: string },
): CudaGraphSizes {
  const q = 1 + (o.numSpeculativeTokens ?? 0);
  const mode = (o.mode ?? 'FULL_AND_PIECEWISE').toUpperCase();
  const blackwell = o.sm != null && o.sm >= 100 && o.sm < 110 && vAtLeast(version, [0, 28, 0]);
  const platformMax = blackwell ? 1024 : 512;
  const mnbt = o.maxNumBatchedTokens;
  let max = o.maxCaptureSize ?? Math.min(o.maxNumSeqs * q * 2, platformMax);
  max = Math.min(mnbt, max);
  let sizes: number[];
  if (o.captureSizes?.length) sizes = [...new Set(o.captureSizes.filter(x => x <= mnbt))].sort((a, b) => a - b);
  else {
    sizes = [1, 2, 4].filter(x => x <= max);
    for (let x = 8; x < Math.min(max + 1, 256); x += 8) sizes.push(x);
    for (let x = 256; x <= max; x += 16) sizes.push(x);
    if (vAtLeast(version, [0, 21, 0]) && mnbt <= max && !sizes.includes(mnbt)) sizes.push(mnbt);
    if (vAtLeast(version, [0, 29, 0]) && o.maxCaptureSize == null && q === 1 && o.maxNumSeqs <= max && o.maxNumSeqs <= mnbt) sizes.push(o.maxNumSeqs);
    sizes = [...new Set(sizes)].sort((a, b) => a - b);
  }
  // compilation.py adjust_cudagraph_sizes_for_spec_decode: round every size up to a multiple of the decode query length.
  if (q > 1 && sizes.length) {
    const cap = sizes[sizes.length - 1];
    const r = [...new Set(sizes.map(x => Math.ceil(x / q) * q).filter(x => x <= cap))].sort((a, b) => a - b);
    sizes = r.length ? r : q <= cap ? [q] : [];
  }
  const maxCaptureSize = sizes[sizes.length - 1] ?? 0;
  if (mode === 'NONE') return { piecewise: [], full: [], maxCaptureSize: 0, mode, decodeQueryLen: q };
  const fullDecode = sizes.filter(x => x <= o.maxNumSeqs * q && x >= q);
  return {
    piecewise: mode === 'FULL' || mode === 'FULL_DECODE_ONLY' ? [] : sizes,
    full: mode === 'PIECEWISE' ? [] : mode === 'FULL' ? sizes : fullDecode,
    maxCaptureSize, mode, decodeQueryLen: q,
  };
}

/**
 * What vLLM subtracts from the KV budget for CUDA graphs (v0.20.0+). vLLM itself
 * does not compute this: `profile_cudagraph_memory` (gpu_model_runner.py)
 * captures the two largest graphs of each mode into a throwaway pool and
 * extrapolates, `max(first capture per mode) + sum over modes of (N - 1) x
 * second capture`, "the first graph sets the pool, later graphs add little".
 * The two measured terms are estimated here from the capture sizes and the model:
 *   first capture  = the pool the largest graph allocates: a fixed term (the fit put
 *                    no weight on the activations at the largest size), plus the v0.26
 *                    profiling transient on linear-attention hybrids (#50780);
 *   per graph      = per FULL graph a cost per decoder layer (the graph's kernels);
 *                    per PIECEWISE graph vLLM's own 1 MiB floor.
 * Those constants are fitted to the estimates vLLM printed in public logs
 * (scripts/serve-check-validation.ts table D) and are the only fitted part.
 * Model Runner V2, the default for the architectures in
 * DEFAULT_V2_MODEL_RUNNER_ARCHITECTURES from v0.22.0, returned 0 from its
 * profile_cudagraph_memory until v0.29.0 (#49224), so those launches subtract nothing.
 */
export interface CudaGraphEstimate { gib: number; sizes: CudaGraphSizes; firstGib: number; perGraphGib: { piecewise: number; full: number }; basis: string; skipped?: string }

/** vllm/config/vllm.py DEFAULT_V2_MODEL_RUNNER_ARCHITECTURES per release (v0.22.0 to v0.28.0; from v0.29.0 V2 is the default and estimates graphs). */
const V2_DEFAULT_ARCHS: Array<{ since: number[]; archs: string[] }> = [
  { since: [0, 22, 0], archs: ['Qwen3ForCausalLM'] },
  { since: [0, 23, 0], archs: ['LlamaForCausalLM', 'MistralForCausalLM', 'Qwen3ForCausalLM'] },
  { since: [0, 24, 0], archs: ['Qwen3ForCausalLM', 'DeepseekV2ForCausalLM', 'Qwen2MoeForCausalLM', 'GraniteMoeForCausalLM', 'LlamaForCausalLM', 'MistralForCausalLM'] },
  { since: [0, 25, 0], archs: ['DeepseekV2ForCausalLM', 'Qwen2MoeForCausalLM', 'GraniteMoeForCausalLM'] },
  { since: [0, 26, 0], archs: ['DeepseekV2ForCausalLM', 'GraniteMoeForCausalLM', 'InklingForCausalLM', 'InklingForConditionalGeneration', 'LongcatFlashNgramForCausalLM', 'Qwen2MoeForCausalLM'] },
  { since: [0, 27, 0], archs: ['DeepseekV2ForCausalLM', 'GraniteMoeForCausalLM', 'InklingForCausalLM', 'InklingForConditionalGeneration', 'KimiK3ForConditionalGeneration', 'LongcatFlashNgramForCausalLM', 'Qwen2MoeForCausalLM'] },
  { since: [0, 28, 0], archs: ['DeepseekV2ForCausalLM', 'DeepseekV4ForCausalLM', 'GraniteMoeForCausalLM', 'InklingForCausalLM', 'InklingForConditionalGeneration', 'KimiK3ForConditionalGeneration', 'LongcatFlashNgramForCausalLM', 'Qwen2MoeForCausalLM'] },
];
export function vllmV2RunnerSkipsGraphEstimate(version: number[], architectures: unknown): boolean {
  if (!vAtLeast(version, [0, 22, 0]) || vAtLeast(version, [0, 29, 0])) return false;
  const row = [...V2_DEFAULT_ARCHS].reverse().find(r => vAtLeast(version, r.since));
  const archs = Array.isArray(architectures) ? architectures.map(String) : [];
  return !!row && archs.some(a => row.archs.includes(a));
}

/** Fitted constants (MiB). See the doc comment above; refit with scripts/serve-check-validation.ts. */
export interface CudaGraphFit { firstBaseMib: number; perPiecewiseMibPerLayer: number; perFullMib: number; perFullMibPerLayer?: number }
/**
 * Fitted on the ten public logs with vLLM's printed estimate from issues numbered below
 * 45000 (in-sample), the per-FULL form chosen by leave-one-out on those ten; the later
 * issues are the out-of-sample check (scripts/serve-check-validation.ts table D:
 * `--fit-cudagraph` reproduces these numbers).
 * A PIECEWISE graph comes out at vLLM's own 1 MiB floor per graph.
 */
export const CUDA_GRAPH_FIT: CudaGraphFit = { firstBaseMib: 240, perPiecewiseMibPerLayer: 0, perFullMib: 0, perFullMibPerLayer: 0.2 };

export function vllmCudaGraphEstimate(
  config: Record<string, unknown> | null,
  o: { version: number[]; maxNumSeqs: number; maxNumBatchedTokens: number; sm: number | null; tp: number; pp: number; actBytes: number; args?: ServeArgs; fit?: CudaGraphFit },
): CudaGraphEstimate {
  const a = o.args ?? {};
  // models/config.py GptOssForCausalLMConfig: max capture size 1024 unless the user set sizes (992 as an explicit list in v0.11).
  const gptOss = Array.isArray(config?.architectures) && (config!.architectures as unknown[]).includes('GptOssForCausalLM') && a.cudagraphCaptureSizes == null && a.maxCudagraphCaptureSize == null;
  const sizes = vllmCudaGraphSizes(o.version, { maxNumSeqs: o.maxNumSeqs, maxNumBatchedTokens: o.maxNumBatchedTokens, sm: o.sm, numSpeculativeTokens: a.numSpeculativeTokens, captureSizes: a.cudagraphCaptureSizes,
    maxCaptureSize: a.maxCudagraphCaptureSize ?? (gptOss ? (vAtLeast(o.version, [0, 12, 0]) ? 1024 : 992) : undefined), mode: a.cudagraphMode });
  const words = `PIECEWISE ${sizes.piecewise.length} sizes (largest ${sizes.piecewise[sizes.piecewise.length - 1] ?? 0}), FULL ${sizes.full.length} (largest ${sizes.full[sizes.full.length - 1] ?? 0})`;
  if (config && vllmV2RunnerSkipsGraphEstimate(o.version, config.architectures)) {
    return { gib: 0, sizes, firstGib: 0, perGraphGib: { piecewise: 0, full: 0 }, skipped: 'v2-runner',
      basis: `0: this architecture runs on Model Runner V2 by default in this release, whose profile_cudagraph_memory returned 0 until v0.29.0 (vllm-project/vllm#49224); the graphs (${words}) are still captured after the KV cache is sized` };
  }
  const c = config ? textConfigOf(config) : {};
  const layers = Math.ceil((posInt(c.num_hidden_layers) ?? 32) / o.pp);
  const S = Math.max(sizes.piecewise[sizes.piecewise.length - 1] ?? 0, sizes.full[sizes.full.length - 1] ?? 0);
  const F = o.fit ?? CUDA_GRAPH_FIT;
  // v0.26.x: the first FULL sample runs at profile_seq_lens = max_num_batched_tokens // size, and on a
  // linear-attention hybrid that pass allocates ~128 KiB per batched context token (36 GDN layers,
  // Qwen3.5-122B-A10B), which the estimator charges as graph memory (vllm-project/vllm#50780; absent in
  // 0.23.x per that report, and the 0.27.1 / 0.29.0 logs we have show small estimates again).
  const lt = Array.isArray(c.layer_types) ? (c.layer_types as unknown[]).map(String) : null;
  const interval = posInt(c.full_attention_interval);
  const linearLayers = lt ? lt.filter(x => /linear|deltanet|gdn/i.test(x)).length : interval ? (posInt(c.num_hidden_layers) ?? 0) - Math.floor((posInt(c.num_hidden_layers) ?? 0) / interval) : 0;
  const transientMib = vAtLeast(o.version, [0, 26, 0]) && !vAtLeast(o.version, [0, 27, 0]) && sizes.full.length > 0 && linearLayers > 0
    ? (o.maxNumBatchedTokens * linearLayers * (128 / 36)) / 1024 / o.tp : 0;
  const firstMib = S > 0 ? F.firstBaseMib + transientMib : 0;
  const perP = Math.max(1, F.perPiecewiseMibPerLayer * (layers + 1));
  const perF = Math.max(1, F.perFullMib + (F.perFullMibPerLayer ?? 0) * (layers + 1));
  const nP = sizes.piecewise.length, nF = sizes.full.length;
  const totalMib = firstMib + (nP > 1 ? (nP - 1) * perP : 0) + (nF > 1 ? (nF - 1) * perF : 0);
  return {
    gib: totalMib / 1024, sizes, firstGib: firstMib / 1024, perGraphGib: { piecewise: perP / 1024, full: perF / 1024 },
    basis: `estimate of vLLM's own estimate: ${words}; first capture ${firstMib.toFixed(0)} MiB (the pool at ${S} tokens${transientMib ? `, of which ${transientMib.toFixed(0)} MiB is the v0.26 profiling transient on ${linearLayers} linear-attention layers, #50780` : ''}) + (N - 1) x ${perP.toFixed(1)} MiB per PIECEWISE graph + (N - 1) x ${perF.toFixed(1)} MiB per FULL graph, the structure of profile_cudagraph_memory with its two measured terms fitted to public logs`,
  };
}

/**
 * What vLLM's startup profile run sends through a vision tower before it sizes
 * the KV cache (`GPUModelRunner.profile_run`, vllm/multimodal/encoder_budget.py,
 * `compute_mm_encoder_budget` in vllm/v1/core/encoder_cache_manager.py):
 *   budget = max(max_num_batched_tokens, max tokens per item) (compute and cache budgets
 *            both default to max_num_batched_tokens, then each is raised to one item);
 *   items  = max(1, min(budget // tokens per item, max_num_seqs x items per prompt)),
 *            items per prompt = max(1, min(limit_mm_per_prompt, max_model_len // tokens per item));
 *   one forward of the tower over `items` dummy items of the maximum feature size, whose
 *   outputs stay in the encoder cache while the language model's own dummy pass runs.
 * Tokens per item: gemma-3 `mm_tokens_per_image` (256) per crop, one crop unless
 * do_pan_and_scan (then 1 + pan_and_scan_max_num_crops, default 4; gemma3_mm.py);
 * Qwen2-VL / Qwen2.5-VL max_pixels / (patch x merge)^2 with max_pixels 12845056
 * (transformers Qwen2VLImageProcessor), Qwen3-VL longest_edge 16777216 at patch 16:
 * 16384 tokens per image by default (smart_resize). Each output token is
 * merge^2 patches through the ViT; gemma-3's SigLIP sees (896 / 14)^2 = 4096
 * patches per crop and pools them to 256.
 * The tower's peak is an estimate: one layer's live tensors at the widest point
 * (residual, normed input and the MLP intermediates: 2 x hidden + 2 x intermediate,
 * 3 x for a gated MLP) times the patch count, plus the pixel input. Attention is
 * taken as memory-linear (flash / memory-efficient SDPA); a backend that
 * materialises the score matrix (#37736, MATH SDPA on MI250) needs far more.
 * Only the image modality is sized. Encoder CUDA graphs are off by default in both
 * engines and are not counted.
 */
export interface EncoderProfile {
  family: 'gemma3' | 'qwen2-vl' | 'qwen2.5-vl' | 'qwen3-vl';
  modality: 'image';
  tokensPerItem: number;
  patchesPerItem: number;
  budgetTokens: number;
  items: number;
  /** Peak of the tower's forward over all items, GiB. */
  peakGib: number;
  /** Encoder outputs held in the encoder cache during the language model's dummy pass, GiB. */
  outputsGib: number;
  /** Vision tower weights, GiB at the model dtype (already inside the graph's parameter count). */
  towerWeightsGib: number;
  basis: string;
  notes: string[];
}

/** Vision tower parameters from vision_config (attention 4h^2, MLP 2 or 3 x h x I per layer), or null without one. */
export function visionTowerParams(config: Record<string, unknown> | null): number | null {
  const v = (config?.vision_config ?? null) as Record<string, unknown> | null;
  if (!v || typeof v !== 'object') return null;
  const mt = String(config?.model_type ?? '').toLowerCase();
  const h = posInt(v.hidden_size) ?? posInt(v.embed_dim);
  const depth = posInt(v.depth) ?? posInt(v.num_hidden_layers);
  if (!h || !depth) return null;
  const inter = posInt(v.intermediate_size) ?? Math.round(h * (Number(v.mlp_ratio) || 4));
  const gated = /qwen2_5_vl/.test(mt);
  return depth * (4 * h * h + 4 * h + (gated ? 3 : 2) * h * inter + inter + 5 * h);
}

export function vllmEncoderProfile(
  config: Record<string, unknown> | null,
  o: { maxNumBatchedTokens: number; maxNumSeqs: number; maxModelLen: number; actBytes: number; limitPerPrompt?: Record<string, number>; mmProcessorKwargs?: Record<string, unknown>; skip?: boolean },
): EncoderProfile | null {
  if (!config || o.skip) return null;
  const v = (config.vision_config ?? null) as Record<string, unknown> | null;
  if (!v || typeof v !== 'object') return null;
  const mt = String(config.model_type ?? '').toLowerCase();
  const arch = String((config.architectures as unknown[] | undefined)?.[0] ?? '');
  const t = textConfigOf(config);
  const textHidden = posInt(t.hidden_size) ?? posInt(config.hidden_size) ?? 4096;
  const kw = o.mmProcessorKwargs ?? {};
  const limit = o.limitPerPrompt?.image;
  if (limit === 0) return null;
  let family: EncoderProfile['family'];
  let tokens: number, patches: number, h: number, inter: number, gated: boolean, depth: number, pixelBytesPerItem: number;
  const notes: string[] = [];
  if (mt === 'gemma3' || /Gemma3ForConditionalGeneration/.test(arch)) {
    family = 'gemma3';
    const img = posInt(v.image_size) ?? 896, patch = posInt(v.patch_size) ?? 14;
    const perCrop = posInt(config.mm_tokens_per_image) ?? 256;
    const crops = kw.do_pan_and_scan === true ? 1 + (posInt(kw.pan_and_scan_max_num_crops) ?? 4) : 1;
    tokens = perCrop * crops;
    patches = (img / patch) ** 2 * crops;
    h = posInt(v.hidden_size) ?? 1152; inter = posInt(v.intermediate_size) ?? 4304; gated = false; depth = posInt(v.num_hidden_layers) ?? 27;
    pixelBytesPerItem = crops * 3 * img * img * o.actBytes;
  } else if (/qwen2_vl|qwen2_5_vl|qwen3_vl/.test(mt) || /Qwen(2|2_5|3)VL/.test(arch)) {
    family = /qwen3_vl|Qwen3VL/.test(mt + arch) ? 'qwen3-vl' : /qwen2_5_vl|Qwen2_5_VL/.test(mt + arch) ? 'qwen2.5-vl' : 'qwen2-vl';
    const patch = posInt(v.patch_size) ?? (family === 'qwen3-vl' ? 16 : 14);
    const merge = posInt(v.spatial_merge_size) ?? 2;
    const temporal = posInt(v.temporal_patch_size) ?? 2;
    const unit = (patch * merge) ** 2;
    const maxPixels = posInt(kw.max_pixels) ?? posInt((kw.size as Record<string, unknown> | undefined)?.longest_edge) ?? (family === 'qwen3-vl' ? 16777216 : 12845056);
    tokens = Math.max(1, Math.floor(maxPixels / unit));
    patches = tokens * merge * merge;
    h = posInt(v.hidden_size) ?? posInt(v.embed_dim) ?? 1280;
    if (family === 'qwen2-vl') { h = posInt(v.embed_dim) ?? 1280; inter = Math.round(h * (Number(v.mlp_ratio) || 4)); gated = false; }
    else { inter = posInt(v.intermediate_size) ?? (family === 'qwen3-vl' ? 4304 : 3420); gated = family === 'qwen2.5-vl'; }
    depth = posInt(v.depth) ?? posInt(v.num_hidden_layers) ?? 32;
    pixelBytesPerItem = patches * 3 * temporal * patch * patch * o.actBytes;
    if (o.limitPerPrompt?.video !== 0 && o.maxModelLen > 2 * tokens) notes.push('video is not sized: at this max length vLLM may profile one video item instead of images, with more tokens than an image (the log says which: "profiled with N video items")');
  } else return null;
  const budget = Math.max(o.maxNumBatchedTokens, tokens);
  const perPrompt = Math.max(1, Math.min(limit ?? 999, Math.floor(o.maxModelLen / tokens)));
  const items = Math.max(1, Math.min(Math.floor(budget / tokens), o.maxNumSeqs * perPrompt));
  const P = items * patches;
  const peak = P * (2 * h + (gated ? 3 : 2) * inter) * o.actBytes + items * pixelBytesPerItem;
  const outputs = items * tokens * textHidden * o.actBytes;
  const towerParams = visionTowerParams(config) ?? depth * (4 * h * h + 4 * h + (gated ? 3 : 2) * h * inter + inter + 5 * h);
  return {
    family, modality: 'image', tokensPerItem: tokens, patchesPerItem: patches, budgetTokens: budget, items,
    peakGib: peak / GiB, outputsGib: outputs / GiB, towerWeightsGib: (towerParams * o.actBytes) / GiB,
    basis: `estimate: vLLM profiles the vision tower with ${items} image item${items === 1 ? '' : 's'} of ${tokens.toLocaleString('en-US')} tokens (budget ${budget.toLocaleString('en-US')} = max(max_num_batched_tokens, one item); ${(P).toLocaleString('en-US')} patches through ${depth} layers of width ${h}); the peak is one layer's MLP intermediates at that patch count plus the pixel input`,
    notes,
  };
}

/**
 * SGLang's own default `mem_fraction_static`, ported from
 * python/sglang/srt/arg_groups/memory_hook.py (`handle_gpu_memory_settings`,
 * `reserve_for_graph_mb`, `reserve_for_deepep_a2a_mb`):
 *   tier defaults by nvidia-smi memory: chunked_prefill_size 2048 / 4096 / 4096 /
 *   8192 / 8192 / 16384 and decode CUDA graph max_bs 8 / 48|160 / 32|160 / 256|512 /
 *   256|512 / 512 (the second figure at TP >= 4), capped by --max-running-requests;
 *   reserved_mem (MB) = 512 + 1.5 x max(chunked_prefill, 2048) + (tp x pp / 8) x 1024
 *     + decode max_bs x 2 + (prefill graph sizes x 8, or 1.5 GiB on an MLA backend)
 *     [+ DP-attention padding], floored at 10 GiB above 60 GiB, + 2 GiB DeepEP;
 *   mem_fraction_static = round((gpu_mem - reserved_mem) / gpu_mem, 3).
 * The post-capture KV sizing path (SGLANG_ENABLE_POST_CAPTURE_KV_SIZING, off by
 * default) and the VLM adjustment are not modelled.
 */
export function sglangMemoryDefaults(o: {
  gpuMemMiB: number; tp: number; pp: number; chunkedPrefill?: number; maxRunningRequests?: number;
  mla: boolean; dpAttention?: number; deepep?: boolean; disableCudaGraph?: boolean; modelPath?: string;
}): { chunkedPrefill: number; decodeMaxBs: number; prefillGraphSizes: number; reservedMb: number; memFractionStatic: number; terms: Array<{ what: string; mb: number }> } {
  const g = o.gpuMemMiB;
  let cp: number, bs: number;
  if (g < 20 * 1024) { cp = 2048; bs = 8; }
  else if (g < 35 * 1024) { cp = 4096; bs = o.tp < 4 ? 48 : 160; }
  else if (g < 60 * 1024) { cp = 4096; bs = o.tp < 4 ? 32 : 160; }
  else if (g < 90 * 1024) { cp = 8192; bs = o.tp < 4 ? 256 : 512; }
  else if (g < 160 * 1024) { cp = 8192; bs = o.tp < 4 ? 256 : 512; }
  else { cp = 16384; bs = 512; }
  if (o.chunkedPrefill != null) cp = o.chunkedPrefill;
  if (o.maxRunningRequests != null && bs > o.maxRunningRequests) bs = o.maxRunningRequests;
  // Prefill CUDA graph token buckets (cuda_graph_hook.py generate_prefill_cuda_graph_batch_sizes).
  let prefillMax = o.mla ? 2048 : cp;
  if (/llama-2/i.test(o.modelPath ?? '')) prefillMax = Math.min(prefillMax, 4096);
  const sizes: number[] = [];
  for (let s = 4; s <= 32; s += 4) sizes.push(s);
  for (let s = 48; s <= 256; s += 16) sizes.push(s);
  for (let s = 288; s <= 512; s += 32) sizes.push(s);
  for (let s = 576; s <= 1024; s += 64) sizes.push(s);
  for (let s = 1280; s <= 4096; s += 256) sizes.push(s);
  for (let s = 4608; s <= prefillMax; s += 512) sizes.push(s);
  const prefillGraphSizes = sizes.filter(s => s <= prefillMax).length;
  const terms: Array<{ what: string; mb: number }> = [];
  const act = Math.max(cp > 0 ? cp : 0, 2048);
  terms.push({ what: 'constant (attention metadata) + activation slack', mb: 512 + act * 1.5 });
  terms.push({ what: `parallel slack (TP ${o.tp} x PP ${o.pp} / 8 x 1 GiB)`, mb: (o.tp * o.pp / 8) * 1024 });
  if (!o.disableCudaGraph) {
    terms.push({ what: `decode CUDA graphs (max_bs ${bs} x 2 MB)`, mb: bs * 2 });
    if (o.dpAttention && o.dpAttention > 1) terms.push({ what: 'DP-attention padding', mb: bs * o.dpAttention * 3 + (bs > 300 ? bs * o.dpAttention * 1.5 : 0) });
    terms.push({ what: o.mla ? 'prefill CUDA graphs (MLA backend, 1.5 GiB)' : `prefill CUDA graphs (${prefillGraphSizes} sizes x 8 MB)`, mb: o.mla ? 1.5 * 1024 : prefillGraphSizes * 8 });
  }
  let reserved = terms.reduce((s, t) => s + t.mb, 0);
  if (g > 60 * 1024 && reserved < 10 * 1024) { terms.push({ what: 'floor to 10 GiB above 60 GiB cards', mb: 10 * 1024 - reserved }); reserved = 10 * 1024; }
  if (o.deepep && !o.disableCudaGraph) { terms.push({ what: 'DeepEP all-to-all buffers', mb: 2048 }); reserved += 2048; }
  return { chunkedPrefill: cp, decodeMaxBs: bs, prefillGraphSizes, reservedMb: reserved, memFractionStatic: Math.round(((g - reserved) / g) * 1000) / 1000, terms };
}

/** llama.cpp's SWA cache size in cells (src/llama-kv-cache-iswa.cpp): GGML_PAD(min(n_ctx, n_swa x (unified ? n_seq : 1) + n_ubatch), 256). */
export function llamacppSwaCells(nCtx: number, nSwa: number, nSeq: number, unified: boolean, nUbatch = 512): number {
  return Math.min(Math.ceil(Math.min(nCtx, nSwa * (unified ? nSeq : 1) + nUbatch) / 256) * 256, Math.max(nCtx, Math.ceil(nCtx / 256) * 256));
}

// ── Quantization: per-engine minimum compute capability (generated tables) ─────

/** Methods vLLM moved out of tree; the generated registry tables only show them as absent. */
export const VLLM_PLUGIN_MIGRATIONS: Record<string, { since: string; plugin: string; pr: string }> = {
  gguf: { since: '0.24.0', plugin: 'vllm-gguf-plugin', pr: '#39612' },
  bitsandbytes: { since: '0.28.0', plugin: 'vllm-bnb-plugin', pr: '#43529' },
};

/** The generated table for an engine and version: the newest pinned release not newer than the version. */
export function quantTableFor(engine: 'vllm' | 'sglang', version: number[] | null): EngineQuantTable | null {
  const ts = ENGINE_QUANT_TABLES.filter(t => t.engine === engine)
    .map(t => ({ t, v: readEngineVersion(t.tag)! }))
    .sort((a, b) => (vAtLeast(a.v, b.v) ? 1 : -1));
  if (!ts.length) return null;
  if (!version) return ts[ts.length - 1].t;
  const fit = ts.filter(x => vAtLeast(version, x.v));
  return (fit.length ? fit[fit.length - 1] : ts[0]).t;
}

/** The engine's registry name for a checkpoint's quant method (and the compressed-tensors scheme, when there is one). */
export function engineQuantKey(raw: string | null, qc: Record<string, unknown> | null): { method: string; scheme: string | null } | null {
  if (!raw) return null;
  const m = String(raw).toLowerCase();
  if (m !== 'compressed-tensors') return { method: m, scheme: null };
  const groups = (qc?.config_groups ?? {}) as Record<string, { weights?: { num_bits?: number; type?: string }; input_activations?: { num_bits?: number; type?: string } | null }>;
  const g = Object.values(groups)[0];
  const w = g?.weights, a = g?.input_activations;
  let scheme: string | null = null;
  if (w?.num_bits === 8 && w.type === 'float') scheme = a?.num_bits === 8 ? 'w8a8fp8' : 'w8a16fp8';
  else if (w?.num_bits === 4 && w.type === 'float') scheme = a?.num_bits === 4 ? 'w4a4fp4' : 'w4a16fp4';
  else if (w?.num_bits === 8 && a?.num_bits === 8) scheme = 'w8a8int8';
  else if (w?.num_bits === 4 && a?.num_bits === 8) scheme = a.type === 'float' ? 'w4a8fp8' : 'w4a8int';
  else if (w?.num_bits) scheme = 'wna16';
  return { method: 'compressed-tensors', scheme };
}

/**
 * Whether vLLM accepts `--quantization <flag>` for a checkpoint whose config.json says
 * quant_method <declared>, for the cases read from the source; null where this does not decide
 * (no quant_method, ModelOpt, or a method whose override is not read here), so the caller falls
 * back to comparing normalised names.
 *
 * vLLM `ModelConfig._verify_quantization` (vllm/config/model.py at v0.32.0) asks each override method
 * whether it takes the checkpoint over, then refuses when `--quantization` still differs from the
 * checkpoint's quant_method as a string. At v0.32.0 AutoAWQConfig takes quant_method "awq" for
 * --quantization awq, awq_marlin, auto_awq or marlin, AutoGPTQConfig takes "gptq" for gptq,
 * gptq_marlin, auto_gptq or marlin, MoeWNA16Config takes either for moe_wna16, and
 * CompressedTensorsConfig and Fp8Config have no override, so a compressed-tensors checkpoint loads
 * only with --quantization compressed-tensors (or none).
 */
export function vllmAcceptsQuantFlag(declared: string | null, flag: string): boolean | null {
  const f = flag.toLowerCase();
  if (!declared || !f || f === 'none') return null;
  if (f === declared) return true;
  if (declared === 'awq') return ['awq', 'awq_marlin', 'auto_awq', 'marlin', 'moe_wna16'].includes(f);
  if (declared === 'gptq') return ['gptq', 'gptq_marlin', 'auto_gptq', 'marlin', 'moe_wna16'].includes(f);
  if (declared === 'compressed-tensors') return false;
  return null;
}
const VLLM_QUANT_VERIFY_SOURCE = 'https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/config/model.py#L1370-L1449 (_verify_quantization); overrides in vllm/model_executor/layers/quantization/auto_awq.py#L263-L286 and auto_gptq.py#L214-L233';
const VLLM_QUANT_OVERRIDES_NOTE = 'at v0.32.0 an awq checkpoint is taken over only for awq, awq_marlin, auto_awq, marlin or moe_wna16, a gptq checkpoint only for gptq, gptq_marlin, auto_gptq, marlin or moe_wna16, and a compressed-tensors checkpoint by nothing.';

/**
 * An fp8 KV cache (`--kv-cache-dtype fp8`, `fp8_e4m3`, `fp8_e5m2`) on a card, for standard (non-MLA)
 * attention in vLLM, read from the attention backends at v0.24.0 and at main on 2026-11-29 (6d779a4ff1):
 *   - FlashAttention takes an fp8 KV cache only as FA3 on sm90 or FA4 on sm100 (fa_utils.py
 *     flash_attn_supports_kv_cache_dtype), and no FlashAttention runs below sm80;
 *   - FlashInfer takes fp8 from sm80 to sm121 (flashinfer.py supports_compute_capability; the sm75
 *     floor is raised to sm80 while flashinfer-ai/flashinfer#3620 is open);
 *   - Triton is selected on any card and raises "FP8 KV cache is not supported by the Triton
 *     attention backend ... native FP8 (fp8e4nv) requires SM89+" below sm89 (triton_attn.py, from v0.24.0).
 * So below sm80 the only backend left for fp8 is Triton, which refuses it at startup; from sm80 to
 * sm89 the cache runs through FlashInfer.
 */
export const VLLM_KV_FP8_SINCE = '0.24.0';
const VLLM_KV_FP8_SOURCE = 'https://github.com/vllm-project/vllm/blob/v0.24.0/vllm/v1/attention/backends/triton_attn.py#L471-L480 (Triton refuses fp8 KV below sm89); flashinfer.py#L426-L434 (FlashInfer from sm80); flash_attn.py#L206-L207 and fa_utils.py flash_attn_supports_kv_cache_dtype (FlashAttention from sm80, fp8 KV only on sm90 / sm100)';

// ── Memory, the way each engine sizes it ─────────────────────────────────────

interface EngineMemoryCtx {
  engine: ServeEngine;
  args: ServeArgs;
  card: GpuHardware;
  config: Record<string, unknown>;
  layout: KvLayout;
  tp: number; pp: number; ep: boolean;
  servedLen: number;
  kvTokensAllocated: number | null;
  weightsPerGpuBytes: number;
  weights: { bytes: number; basis: string };
  kvBytes: number; kvName: string;
  actBytes: number;
  vllmDefaults: ReturnType<typeof vllmVersionDefaults> | null;
  /** The engine release as a tuple, for the version-gated pieces of the reserve. */
  engineVersionTuple?: number[] | null;
  sglDefault: ReturnType<typeof sglangMemoryDefaults> | null;
  versionLabel: string | null;
  gpus: number;
  shareWord: string;
  /** --gpu-mem-used: GiB other processes hold on each GPU before the engine starts. */
  usedGib?: number;
}

const gib = (x: number) => `${x.toFixed(2)} GiB`;

/**
 * Memory per GPU with the engine's own arithmetic. Every number is a
 * prediction: what the engine would log at startup, not what it logged.
 */
function engineMemory(x: EngineMemoryCtx): { memory: ServeMemory; findings: ServeFinding[]; checked: string[] } | null {
  const { engine, args, card, layout, servedLen } = x;
  const findings: ServeFinding[] = [];
  const checked: string[] = [];
  const weightsGib = x.weightsPerGpuBytes / GiB;
  const total = cardTotalGiB(card.id, card.memoryGB);
  // PP: each rank holds its stage's layers; size the first stage (it holds at least as many as the rest).
  const stage: KvLayout = x.pp > 1 ? { ...layout, layers: layout.layers.slice(0, cdiv(layout.layers.length, x.pp)) } : layout;
  const kvPerTok = kvBytesPerTokenOf(stage);
  const statePerSeq = stage.layers.reduce((s, l) => s + (l.stateBytes ?? 0), 0);
  const base = {
    weightsBasis: x.weights.basis,
    weightsGbTotal: x.weights.bytes / 1e9,
    weightsGbPerGpu: x.weightsPerGpuBytes / 1e9,
    kvBytesPerTokenPerGpu: kvPerTok,
    stateBytesPerSequencePerGpu: statePerSeq,
    method: 'engine' as const,
    cardTotalGib: total.gib,
    cardTotalSource: total.source,
    layoutNotes: stage.notes,
  };

  if (engine === 'vllm' && x.vllmDefaults) {
    const D = x.vllmDefaults;
    const util = args.gpuMemoryUtilization ?? D.gpuMemoryUtilization;
    const requested = total.gib * util;
    const used = x.usedGib ?? 0;
    const kvFixed = args.kvCacheMemoryBytes != null ? args.kvCacheMemoryBytes / GiB : null;
    const mnbt = args.maxNumBatchedTokens ?? D.maxNumBatchedTokens;
    const mns = args.maxNumSeqs ?? D.maxNumSeqs;
    const vt = x.engineVersionTuple ?? readEngineVersion(ASSUMED_VLLM_VERSION)!;
    const encoder = vllmEncoderProfile(x.config, { maxNumBatchedTokens: mnbt, maxNumSeqs: mns, maxModelLen: servedLen, actBytes: x.actBytes, limitPerPrompt: args.limitMmPerPrompt, mmProcessorKwargs: args.mmProcessorKwargs, skip: args.skipMmProfiling });
    const cudaGraph = D.cudaGraphsCounted && !args.enforceEager
      ? vllmCudaGraphEstimate(x.config, { version: vt, maxNumSeqs: mns, maxNumBatchedTokens: mnbt, sm: smOfCard(card.id), tp: x.tp, pp: x.pp, actBytes: x.actBytes, args })
      : null;
    const reserve = vllmNonKvReserve(x.config, { weightsGib, tp: x.tp, pp: x.pp, maxNumSeqs: mns, maxNumBatchedTokens: mnbt, cudaGraphsCounted: D.cudaGraphsCounted, enforceEager: !!args.enforceEager, actBytes: x.actBytes, nvlink: card.nvlinkGBs > 0, encoder, cudaGraph });
    const reserveGib = reserve.reduce((s, r) => s + r.gib, 0);
    // --kv-cache-memory-bytes replaces what the utilization leaves (vLLM gpu_worker
    // determine_available_memory returns it after the profile run, unchecked).
    const kvBudget = kvFixed ?? requested - reserveGib;
    // v0.34.0 and later size the cache after warmup unless the launch fixes its size or opts out. The
    // estimate below is still the earlier one; `sizedAfterWarmup` is what lets the report say so.
    const sizedAfterWarmup = D.extensibleKv && kvFixed == null && !(args.flags ?? []).includes('--no-enable-extensible-kv-cache');
    const likelyMore = sizedAfterWarmup && args.gpuMemoryUtilization == null;
    const capOf = (len: number) => vllmKvCapacity(stage, { budgetBytes: Math.max(0, kvBudget) * GiB, maxModelLen: len, blockSize: args.blockSize ?? D.defaultBlockSize ?? undefined, inFlightTokens: D.inFlightBatches * mnbt, printsTokensAs: D.printsTokensAs, encoderTokens: mnbt,
      mambaAlign: D.linearRecurrentAlign && stage.recurrentFamily === 'linear' && !(args.flags ?? []).includes('--no-enable-prefix-caching') });
    const cap = capOf(servedLen);
    if (!cap) return null;
    const perSeqBytes = cap.blocksPerRequest * cap.bytesPerBlock;
    const conc = cap.maxConcurrency;
    const budgetWord = kvFixed != null ? `--kv-cache-memory-bytes ${gib(kvFixed)} (gpu_memory_utilization not used for the KV size)` : `${gib(total.gib)} x ${util} = ${gib(requested)}`;
    const reserveWord = reserve.map(r => `${r.what} ${gib(r.gib)}`).join(' + ');
    const memory: ServeMemory = {
      ...base,
      budgetGbPerGpu: requested * GiB / 1e9,
      kvGbPerSequencePerGpu: perSeqBytes / 1e9,
      kvCapacityGbPerGpu: Math.max(0, kvBudget) * GiB / 1e9,
      tokenCapacity: cap.printedTokens,
      maxConcurrentFullLength: Math.floor(conc * 100) / 100,
      reserve,
      pool: { blockSize: cap.blockSize, numBlocks: cap.numBlocks, groups: cap.groups, printedTokens: cap.printedTokens },
      notCounted: [
        'vLLM measures the activation peak, the non-torch memory and the CUDA graph pool at startup; the figures here for those three are estimates (see each term)',
        'a second process on the same GPU, and memory another tenant frees or takes during profiling',
        ...(encoder ? encoder.notes : x.config.audio_config || (x.config.vision_config && !args.skipMmProfiling && args.limitMmPerPrompt?.image !== 0) ? ['the multimodal encoder\'s profiling run for this architecture (vLLM profiles the vision / audio tower too; sized here for gemma-3 and Qwen2/2.5/3-VL images only, so on this model the activation here is low)'] : []),
      ],
    };
    if (sizedAfterWarmup) {
      findings.push({ rule: 'kv-sized-after-warmup', area: 'memory', severity: 'info',
        title: `${x.versionLabel ?? 'vLLM 0.34.0 and later'} sizes the KV cache after warmup from measured memory; the figures here are the earlier estimate`,
        detail: likelyMore
          ? `From 0.34.0 the extensible KV cache is on by default: the cache is committed after CUDA graph capture and warmup from the memory actually free, less a measured reserve and a margin, and gpu_memory_utilization defaults to 1.0. This estimate still holds back 8% of the card (${gib(total.gib)} x ${util}). Upstream measured 4 to 10% more KV tokens than that on eight models on GB200, so expect the engine's own log to show more than the number here. Nothing in this check has been fitted to a 0.34 log.`
          : `From 0.34.0 the extensible KV cache is on by default: the cache is committed after CUDA graph capture and warmup from the memory actually free, less a measured reserve and a margin. With an explicit --gpu-memory-utilization, upstream measured 1 to 4% fewer KV tokens than the earlier sizing gave, because the new path subtracts the CUDA graph and warmup memory it measured. Nothing in this check has been fitted to a 0.34 log.`,
        fix: '', source: 'https://github.com/vllm-project/vllm/pull/56492' });
    }
    if (used > 0) {
      checked.push('memory-in-use');
      if (total.gib - used < requested) {
        findings.push({ rule: 'free-under-requested', area: 'memory', severity: 'block',
          title: `${gib(used)} already in use leaves ${gib(total.gib - used)} free; vLLM asks for ${gib(total.gib)} x ${util} = ${gib(requested)}`,
          detail: `vLLM compares free memory with the requested share at startup and refuses ("Free memory on device ... on startup is less than desired GPU memory utilization (${util}, ${requested.toFixed(2)} GiB). Decrease GPU memory utilization or reduce GPU memory used by other processes.").`,
          fix: `Lower --gpu-memory-utilization to at most ${(Math.floor(((total.gib - used) / total.gib) * 100) / 100).toFixed(2)}, or free the memory first.`, source: `${VLLM_SRC} vllm/v1/worker/gpu_worker.py init_device` });
      }
    }
    if (kvFixed != null) {
      checked.push('kv-cache-memory-bytes');
      const need = weightsGib + reserveGib + kvFixed;
      if (need > total.gib - used) {
        findings.push({ rule: 'kv-bytes-over-card', area: 'memory', severity: 'block',
          title: `Weights ${gib(weightsGib)} + reserve ${gib(reserveGib)} + --kv-cache-memory-bytes ${gib(kvFixed)} = ${gib(need)} per GPU, over the ${gib(total.gib - used)} ${used > 0 ? 'left free' : 'on the card'}`,
          detail: 'With the KV size fixed, vLLM skips the check against the utilization budget and allocates the cache as asked; the allocation runs out of memory at startup, or the first large batch does.',
          fix: `Set --kv-cache-memory-bytes to at most ${gib(Math.max(0, total.gib - used - weightsGib - reserveGib))}, raise TP, or free memory on the card.` });
      }
    }
    if (kvBudget <= 0) {
      const weightsOnly = weightsGib >= requested;
      // At the 1.0 default the whole card is the budget: a deficit that fits inside the 8% this estimate holds back is not a refusal.
      const insideSlack = likelyMore && !weightsOnly && total.gib - reserveGib > 0;
      findings.push({ rule: weightsOnly ? 'weights-over-budget' : 'no-kv-memory', area: 'memory', severity: insideSlack ? 'warn' : 'block',
        title: weightsOnly ? `Weights alone are ${gib(weightsGib)} per GPU${x.shareWord}, over the ${gib(requested)} budget` : `Weights plus vLLM's own reserve leave no memory for the KV cache`,
        detail: `Budget = ${budgetWord}. Out of it: ${reserveWord}. vLLM refuses at startup ("No available memory for the cache blocks. Try increasing \`gpu_memory_utilization\`").`,
        fix: 'Raise TP (or PP), quantize the weights, raise --gpu-memory-utilization, or use a larger card.', source: `${VLLM_SRC} vllm/v1/core/kv_cache_planning.py _check_enough_kv_cache_memory` });
    } else if (conc < 1) {
      let lo = 0, hi = servedLen;
      while (lo < hi) { const mid = Math.ceil((lo + hi) / 2); const c = capOf(mid); if (c && c.maxConcurrency >= 1) lo = mid; else hi = mid - 1; }
      // Upstream measured up to 10% more KV than this estimate on these versions, so a miss inside that band can go either way.
      const insideBand = likelyMore && perSeqBytes / GiB <= kvBudget * 1.10;
      findings.push({ rule: 'kv-under-one-sequence', area: 'memory', severity: insideBand ? 'warn' : 'block', title: `One ${servedLen}-token request needs ${gib(perSeqBytes / GiB)} of KV per GPU; vLLM would have ${gib(kvBudget)}`,
        detail: `Budget = ${budgetWord}; out of it ${reserveWord}. vLLM refuses at startup ("To serve at least one request with the model's max seq len (${servedLen}), (${(perSeqBytes / GiB).toFixed(2)} GiB KV cache is needed, which is larger than the available KV cache memory (${kvBudget.toFixed(2)} GiB). Based on the available memory, the estimated maximum model length is ${lo}.").`,
        fix: `Serve at most ~${lo} tokens, raise --gpu-memory-utilization, use an fp8 KV cache (--kv-cache-dtype fp8), or raise TP.`, source: `${VLLM_SRC} vllm/v1/core/kv_cache_planning.py _check_enough_kv_cache_memory` });
    } else {
      checked.push('memory-fit');
      if (conc < 1.5) findings.push({ rule: 'kv-borderline', area: 'memory', severity: 'warn', title: `Only ~${conc.toFixed(2)} full-length requests fit after vLLM's own reserve`,
        detail: `${gib(kvBudget)} for KV against ${gib(perSeqBytes / GiB)} per ${servedLen}-token request. Three of the reserve terms are estimates of what vLLM measures, so at this margin the startup check can go either way.`,
        fix: 'Leave more room: lower the max length, use an fp8 KV cache, or raise TP.' });
      if (args.maxNumSeqs != null && args.maxNumSeqs > Math.floor(conc)) findings.push({ rule: 'seqs-over-capacity', area: 'memory', severity: 'warn', title: `--max-num-seqs ${args.maxNumSeqs}, but at most ${Math.floor(conc)} requests fit at the full ${servedLen} tokens`,
        detail: `vLLM's pool would hold ${cap.numBlocks.toLocaleString('en-US')} blocks of ${cap.blockSize} tokens; a full-length request takes ${cap.blocksPerRequest.toLocaleString('en-US')}. Shorter requests pack more, but once long ones arrive the scheduler preempts or queues past ~${Math.floor(conc)}.`,
        fix: `Set the flag to what fits (${Math.max(1, Math.floor(conc))}), shorten the max length, use an fp8 KV cache, or add GPUs as DP replicas.` });
      if (!findings.some(f => f.rule === 'seqs-over-capacity')) findings.push({ rule: 'kv-capacity', area: 'memory', severity: 'info',
        title: `vLLM would log "GPU KV cache size: ${cap.printedTokens.toLocaleString('en-US')} tokens" and "Maximum concurrency for ${servedLen.toLocaleString('en-US')} tokens per request: ${conc.toFixed(2)}x" (predicted)`,
        detail: `Per GPU: budget ${budgetWord}; ${reserveWord}; KV ${gib(kvBudget)} (${x.kvName}${stage.replicated ? ', KV heads replicated past TP' : ''}). Pool: ${cap.groups.map(g => `${g.layers} ${g.kind} layer${g.layers === 1 ? '' : 's'}`).join(', ')} in blocks of ${cap.blockSize} tokens.`,
        fix: '' });
    }
    return { memory, findings, checked };
  }

  if (engine === 'sglang' && x.sglDefault) {
    const def = x.sglDefault;
    const frac = args.memFractionStatic ?? def.memFractionStatic;
    // _profile_available_bytes: free after weights - pre-load free x (1 - frac), i.e. ~ total x frac - weights.
    const kvBudget = (total.gib - (x.usedGib ?? 0)) * frac - weightsGib;
    const cell = stage.layers.reduce((s, l) => s + (l.kind === 'mamba' || l.kind === 'cross' ? 0 : l.bytesPerToken), 0);
    const tokens = kvBudget > 0 && cell > 0 ? Math.floor((kvBudget * GiB) / cell) : 0;
    const conc = tokens / servedLen;
    const reserveGib = total.gib * (1 - frac);
    const memory: ServeMemory = {
      ...base,
      budgetGbPerGpu: total.gib * frac * GiB / 1e9,
      kvGbPerSequencePerGpu: (cell * servedLen + statePerSeq) / 1e9,
      kvCapacityGbPerGpu: Math.max(0, kvBudget) * GiB / 1e9,
      tokenCapacity: tokens,
      maxConcurrentFullLength: Math.floor(conc * 100) / 100,
      sglangDefault: { memFractionStatic: def.memFractionStatic, reservedMb: def.reservedMb, chunkedPrefill: def.chunkedPrefill, decodeMaxBs: def.decodeMaxBs, terms: def.terms },
      notCounted: [
        'SGLang measures free memory after loading; the CUDA context and NCCL buffers present before the load are not subtracted here',
        ...(stage.layers.some(l => l.kind === 'sliding') ? ['SGLang\'s separate sliding-window pool: sliding layers are counted at the full length here, so the token count is a lower bound for them'] : []),
        ...(stage.layers.some(l => l.kind === 'mamba') ? ['SGLang\'s separate Mamba state pool (max_mamba_cache_size)'] : []),
      ],
    };
    if (args.memFractionStatic != null && args.memFractionStatic > def.memFractionStatic + 0.0005) {
      findings.push({ rule: 'mem-fraction-over-engine-default', area: 'memory', severity: 'warn',
        title: `--mem-fraction-static ${args.memFractionStatic} leaves ${gib(reserveGib)} outside the static pool; SGLang's own formula keeps ${(def.reservedMb / 1024).toFixed(2)} GiB there on this card`,
        detail: `The space outside weights + KV is where activations and CUDA graphs live. SGLang's default (${def.memFractionStatic}) reserves ${def.terms.map(t => `${t.what} ${Math.round(t.mb)} MB`).join(', ')}. Setting a higher fraction contradicts the engine's own arithmetic for chunked_prefill_size ${def.chunkedPrefill} and decode CUDA graphs up to batch ${def.decodeMaxBs}, and is a common source of OOM under the first long prefill.`,
        fix: `Drop the flag (SGLang picks ${def.memFractionStatic}), or lower --chunked-prefill-size / --cuda-graph-max-bs alongside it.`, source: `${SGLANG_SRC} python/sglang/srt/arg_groups/memory_hook.py` });
    }
    if (kvBudget <= 0) {
      findings.push({ rule: 'weights-over-budget', area: 'memory', severity: 'block', title: `Weights ${gib(weightsGib)} per GPU${x.shareWord} are over ${gib(total.gib)} x ${frac} = ${gib(total.gib * frac)}`,
        detail: `SGLang refuses at startup ("Loaded weights leave no GPU memory for the KV cache under --mem-fraction-static=${frac}").`,
        fix: 'Raise TP (or PP), quantize the weights, or use a larger card.', source: `${SGLANG_SRC} python/sglang/srt/mem_cache/kv_cache_configurator.py _profile_available_bytes` });
    } else if (conc < 1) {
      findings.push({ rule: 'kv-under-one-sequence', area: 'memory', severity: 'warn', title: `The KV pool holds ${tokens.toLocaleString('en-US')} tokens, under one ${servedLen}-token request`,
        detail: `${gib(kvBudget)} for KV at ${Math.round(cell).toLocaleString('en-US')} bytes per token (${x.kvName}). The server starts, and the longest requests it advertises cannot be scheduled.`,
        fix: `Serve at most ~${Math.floor(tokens / 1024) * 1024} tokens, use an fp8 KV cache, or raise TP.` });
    } else {
      checked.push('memory-fit');
      if (args.maxNumSeqs != null && args.maxNumSeqs > Math.floor(conc)) findings.push({ rule: 'seqs-over-capacity', area: 'memory', severity: 'warn', title: `--max-running-requests ${args.maxNumSeqs}, but at most ${Math.floor(conc)} requests fit at the full ${servedLen} tokens`,
        detail: `max_total_num_tokens would be ~${tokens.toLocaleString('en-US')} (${gib(kvBudget)} at ${Math.round(cell).toLocaleString('en-US')} bytes per token). Shorter requests pack more; long ones queue past ~${Math.floor(conc)}.`,
        fix: `Set the flag to what fits (${Math.max(1, Math.floor(conc))}), shorten the context, use an fp8 KV cache, or add DP replicas.` });
      if (!findings.some(f => f.rule === 'seqs-over-capacity')) findings.push({ rule: 'kv-capacity', area: 'memory', severity: 'info',
        title: `SGLang would allocate ~${tokens.toLocaleString('en-US')} KV tokens (max_total_num_tokens, predicted): ${Math.floor(conc)} full ${servedLen}-token requests`,
        detail: `Per GPU: ${gib(total.gib)} x mem_fraction_static ${frac}${args.memFractionStatic == null ? ' (SGLang\'s own default)' : ''} = ${gib(total.gib * frac)}, less weights ${gib(weightsGib)}${x.shareWord}, at ${Math.round(cell).toLocaleString('en-US')} bytes per token (${x.kvName}).`, fix: '' });
    }
    return { memory, findings, checked };
  }

  if (engine === 'llamacpp') {
    const nCtx = x.kvTokensAllocated ?? servedLen;
    const nSeq = args.nParallel ?? 1;
    const unified = args.kvUnified ?? (args.nParallel == null);
    const ub = args.nUbatch ?? 512;
    // The layout was sized at 2 bytes per value; llama.cpp's cache type sets the real width.
    const scale = x.kvBytes / 2;
    let kvAlloc = 0;
    const swaNotes: string[] = [];
    // llama.cpp's MLA cache stores K = kv_lora_rank + rope dims and V = kv_lora_rank per token.
    const tcfg = textConfigOf(x.config);
    const lora = num(tcfg.kv_lora_rank) ?? 0, ropeD = num(tcfg.qk_rope_head_dim) ?? 0;
    const mlaFactor = lora ? (2 * lora + ropeD) / (lora + ropeD) : 1;
    for (const l of stage.layers) {
      if (l.kind === 'mamba') { kvAlloc += (l.stateBytes ?? 0) * nSeq; continue; }
      if (l.kind === 'cross') continue;
      const perTok = l.bytesPerToken * scale * (l.kind === 'mla' ? mlaFactor : 1);
      const cells = (l.kind === 'sliding' || l.kind === 'chunked') && !args.swaFull ? llamacppSwaCells(nCtx, l.window ?? nCtx, nSeq, unified, ub) : nCtx;
      if (cells < nCtx && !swaNotes.length) swaNotes.push(`sliding-window layers keep ${cells.toLocaleString('en-US')} cells, not ${nCtx.toLocaleString('en-US')} (GGML_PAD(min(n_ctx, n_swa x n_seq + n_ubatch), 256), ${LLAMACPP_SRC} src/llama-kv-cache-iswa.cpp)`);
      kvAlloc += perTok * cells;
    }
    const kvGb = kvAlloc / 1e9;
    const conc = unified ? Math.max(1, Math.floor(nCtx / servedLen)) : nSeq;
    const memory: ServeMemory = {
      ...base,
      kvBytesPerTokenPerGpu: kvPerTok * scale,
      budgetGbPerGpu: card.memoryGB,
      kvGbPerSequencePerGpu: (kvPerTok * scale * servedLen) / 1e9,
      kvCapacityGbPerGpu: kvGb,
      tokenCapacity: nCtx,
      maxConcurrentFullLength: conc,
      layoutNotes: [...stage.notes, ...swaNotes],
      notCounted: ['llama.cpp\'s compute buffers (measured by --fit / llama-fit-params; not counted here)', 'host RAM for layers left on the CPU'],
    };
    const need = x.weightsPerGpuBytes / 1e9 + kvGb;
    if (need > card.memoryGB - (x.usedGib ?? 0) * GiB / 1e9) {
      const ngl = args.nGpuLayers;
      const explicitAll = ngl === 'all' || (typeof ngl === 'number' && ngl > 0);
      findings.push({ rule: 'memory-over-card', area: 'memory', severity: explicitAll ? 'block' : 'warn',
        title: `Weights ${gbs(x.weightsPerGpuBytes / 1e9)} + KV for ${nCtx} tokens ${gbs(kvGb)} = ${gbs(need)} per GPU, over the ${card.label}`,
        detail: explicitAll
          ? 'llama.cpp allocates the whole -c context up front; with these layers forced onto the GPU the allocation fails at load.'
          : 'With -ngl auto llama.cpp keeps the layers that do not fit on the CPU, which runs, at CPU memory bandwidth for those layers.',
        fix: 'Lower -c, quantize the cache (-ctk q8_0 -ctv q8_0 halves it), pick a smaller quant, or offload fewer layers; llama-fit-params --model <file> prints the -c / -ngl / -ot llama.cpp itself would choose.' });
    } else checked.push('memory-fit');
    return { memory, findings, checked };
  }
  return null;
}

/** Card ids in hardwareSpecs to the GPU ids the vLLM recipes use. */
const RECIPE_GPU_OF: Record<string, string> = { 'h100-sxm': 'h100', 'h200': 'h200', 'b200': 'b200', 'l40s': 'l40s', 'a100-80g': 'a100', 'a100-40g': 'a100' };

/** The vLLM recipe for a model id: its own file, or a variant whose model_id it is. */
export function findRecipe(modelId: string | null): { id: string; recipe: RecipeEntry; variant: string | null } | null {
  if (!modelId) return null;
  const want = modelId.toLowerCase();
  for (const [id, rc] of Object.entries(VLLM_RECIPES.recipes)) if (id.toLowerCase() === want) return { id, recipe: rc, variant: 'default' in rc.variants ? 'default' : null };
  for (const [id, rc] of Object.entries(VLLM_RECIPES.recipes)) for (const [vn, v] of Object.entries(rc.variants)) if (v.modelId && v.modelId.toLowerCase() === want) return { id, recipe: rc, variant: vn };
  return null;
}


// ── The check ────────────────────────────────────────────────────────────────

const gbs = (x: number) => `${x.toFixed(x < 10 ? 2 : 1)} GB`;
/** The facts every TP rule below reads, so the legal sizes are computed by one function. */
export interface TpGeometry {
  numHeads: number | null;
  /** GQA KV heads; null for MLA (its latent cache is not split by head). */
  numKVHeads: number | null;
  /** Vision tower heads when the tower is split with the language model (not --mm-encoder-tp-mode data). */
  visionHeads: number | null;
  /** The FFN width the TP split cuts (dense FFN, or the expert FFN when experts are split rather than placed whole). */
  ffn: number | null;
  /** Width of the checkpoint's quant block along the FFN, when block-quantized. */
  blockN: number | null;
  /** Split layers whose per-rank slice must hold whole quantization groups or blocks (quantGroupSplit.ts). */
  quantSplits?: QuantSplit[];
}

/**
 * Every TP size up to `max` that passes all the TP rules at once: whole
 * attention heads per rank, KV heads divided or exactly replicated, the vision
 * tower's heads, the FFN split, and whole quant blocks per rank. Each rule's
 * fix used to list the sizes that satisfy that rule alone, so Qwen2.5-7B's
 * "1, 2, 4, 7" offered TP 7, which the KV-head and FFN rules then refuse.
 * Shared by every fix here, and by the pre-check sheet, the CLI, the GitHub
 * App and MCP through this module.
 */
/**
 * TpGeometry from a raw Hugging Face config.json, for callers that hold a
 * config rather than a graph (the GitHub App's config-directory comment).
 * Experts are taken as split by TP (no expert parallelism), the engine default.
 */
export function tpGeometryOf(config: Record<string, unknown> | null | undefined): TpGeometry {
  const c = config ? textConfigOf(config) : {};
  const n = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) && v > 0 ? v : null);
  const experts = n(c.num_experts) ?? n(c.num_local_experts) ?? n(c.n_routed_experts);
  const vc = (config?.vision_config ?? null) as Record<string, unknown> | null;
  const q = (c.quantization_config ?? config?.quantization_config ?? null) as Record<string, unknown> | null;
  const wbs = q && Array.isArray(q.weight_block_size) ? n((q.weight_block_size as unknown[])[0]) : null;
  const mla = n(c.kv_lora_rank) != null;
  return {
    numHeads: n(c.num_attention_heads) ?? n(c.n_head),
    numKVHeads: mla ? null : n(c.num_key_value_heads) ?? n(c.num_attention_heads),
    visionHeads: vc ? n(vc.num_heads) ?? n(vc.num_attention_heads) : null,
    ffn: experts != null ? n(c.moe_intermediate_size) ?? n(c.intermediate_size) : n(c.intermediate_size) ?? n(c.ffn_dim),
    blockN: wbs,
    quantSplits: (() => {
      const gr = quantGroupingOf(config, c);
      return gr.kind === 'grouped' ? certainSplits(quantSplitsOf(c, gr.g), gr.g) : undefined;
    })(),
  };
}

export function legalTpSizes(g: TpGeometry, max = 8): number[] {
  const out: number[] = [];
  for (let d = 1; d <= max; d++) {
    if (g.numHeads != null && g.numHeads % d !== 0) continue;
    if (g.numKVHeads != null && g.numKVHeads % d !== 0 && d % g.numKVHeads !== 0) continue;
    if (d > 1 && g.visionHeads != null && g.visionHeads % d !== 0) continue;
    if (d > 1 && g.ffn != null && g.ffn % d !== 0) continue;
    if (d > 1 && g.ffn != null && g.blockN != null && (g.ffn / d) % g.blockN !== 0) continue;
    if (d > 1 && g.quantSplits?.some(s => perRank(s, d) == null || splitBreaks(s, d))) continue;
    out.push(d);
  }
  return out;
}

/**
 * A quantized vision-language checkpoint almost always leaves the vision tower
 * in 16-bit (compressed-tensors `ignore`, AWQ `modules_to_not_convert`,
 * bitsandbytes `llm_int8_skip_modules`, fp8 `ignored_layers` naming `visual` /
 * `vision_tower`); count those parameters with the 16-bit edge.
 */
function visionKeptSplit(split: { total: number; expert: number; edge: number }, config: Record<string, unknown> | null, quant: string | null) {
  if (!quant || !config?.vision_config) return split;
  const qc = (config.quantization_config ?? (textConfigOf(config).quantization_config as unknown) ?? null) as Record<string, unknown> | null;
  if (!qc) return split;
  const lists = ['ignore', 'modules_to_not_convert', 'llm_int8_skip_modules', 'ignored_layers'].map(k => qc[k]).filter(Array.isArray).flat().map(String);
  if (!lists.some(x => /visual|vision/i.test(x))) return split;
  const vp = visionTowerParams(config) ?? 0;
  return { ...split, edge: Math.min(split.total, split.edge + vp) };
}

/** Bytes per parameter for the weights, by part, and the sentence that says so. */
function weightBytes(
  split: { total: number; expert: number; edge: number },
  dtypeBytes: number, quant: string | null, bits: number | null, engine: ServeEngine, ggufType: string | null,
): { bytes: number; basis: string } | null {
  const { total, expert, edge } = split;
  if (engine === 'llamacpp') {
    if (!ggufType) return null;
    const bpw = GGUF_BPW[ggufType];
    return { bytes: total * bpw / 8, basis: `${ggufType} at ${bpw} bits per weight (${GGUF_BPW_SOURCE}); mixed per-tensor types make this approximate` };
  }
  const body = total - edge;
  switch (quant) {
    case null: return { bytes: total * dtypeBytes, basis: `${dtypeBytes} bytes per parameter (${dtypeBytes === 4 ? 'fp32' : '16-bit'})` };
    case 'fp8': return { bytes: body * 1 + edge * 2, basis: 'fp8 weights (1 byte) with the embedding and LM head kept 16-bit' };
    case 'int8': return { bytes: body * 1 + edge * 2, basis: 'int8 weights (1 byte) with the embedding and LM head kept 16-bit' };
    case 'mxfp4': {
      const ex = expert > 0 ? expert : body;
      return { bytes: ex * 4.25 / 8 + (total - ex) * dtypeBytes, basis: 'MXFP4 experts at 4.25 bits (4-bit values plus a shared 8-bit scale per 32) and everything else 16-bit, as gpt-oss\'s modules_to_not_convert lists' };
    }
    case 'nvfp4': return { bytes: body * 4.5 / 8 + edge * 2, basis: 'NVFP4 weights at 4.5 bits (4-bit values plus an fp8 scale per 16), embedding and LM head 16-bit' };
    case 'bitsandbytes': {
      const b = bits === 8 ? 8 : 4.5;
      return { bytes: body * b / 8 + edge * 2, basis: `bitsandbytes ${bits === 8 ? 'int8' : 'nf4'} at ${b} bits, embedding and LM head 16-bit` };
    }
    case 'awq': case 'gptq': case 'marlin': default: {
      const b = (bits ?? 4) + 0.25;
      return { bytes: body * b / 8 + edge * 2, basis: `${bits ?? 4}-bit weights plus group scales (~${b} bits at group size 128), embedding and LM head 16-bit` };
    }
  }
}

/** The language model's geometry from its own config; graph values fill what the config does not state. */
function textGeometry(tc: Record<string, unknown>, fallback: ReturnType<typeof geometryOf>): ReturnType<typeof geometryOf> {
  const heads = posInt(tc.num_attention_heads) ?? posInt(tc.n_head);
  const experts = posInt(tc.n_routed_experts) ?? posInt(tc.num_experts) ?? posInt(tc.num_local_experts) ?? posInt(tc.moe_num_experts);
  const dense = posInt(tc.intermediate_size);
  const moeW = posInt(tc.moe_intermediate_size);
  const hasDense = (posInt(tc.first_k_dense_replace) ?? 0) > 0 || (Array.isArray(tc.mlp_layer_types) && (tc.mlp_layer_types as unknown[]).some(x => /dense/i.test(String(x))));
  return {
    numHeads: heads ?? fallback.numHeads,
    numKVHeads: posInt(tc.num_key_value_heads) ?? heads ?? fallback.numKVHeads,
    hidden: posInt(tc.hidden_size) ?? fallback.hidden,
    ffn: (experts ? (hasDense ? dense ?? moeW : moeW ?? dense) : dense) ?? fallback.ffn,
    numExperts: experts ?? (heads ? null : fallback.numExperts),
    vocab: posInt(tc.vocab_size) ?? fallback.vocab,
  };
}

/**
 * The text config with the defaults transformers fills in when a field is
 * absent (vLLM reads the HF config object, which has them): Gemma3TextConfig's
 * max_position_embeddings is 131072.
 */
const TEXT_MAX_LEN_DEFAULT: Array<[RegExp, number]> = [[/^gemma3_text$/, 131072]];
function textLengthConfig(tc: Record<string, unknown>): Record<string, unknown> {
  if (posInt(tc.max_position_embeddings) != null) return tc;
  const d = TEXT_MAX_LEN_DEFAULT.find(([re]) => re.test(String(tc.model_type ?? '')));
  return d ? { ...tc, max_position_embeddings: d[1] } : tc;
}

/** Derived and published weights may differ by this much before the published size is used. */
export const PUBLISHED_WEIGHTS_TOLERANCE = 0.1;

/**
 * Why a checkpoint is bigger than the weights its config describes, when the
 * reason is known and harmless. A tied-embedding model (`tie_word_embeddings`)
 * shares one vocab x hidden matrix between the embedding and the output head,
 * so the config describes it once, but many repos still store `lm_head.weight`
 * as its own tensor (Qwen3-0.6B: 1.19 GB derived, 1.50 GB stored). If adding
 * that one matrix closes the gap to within the tolerance, the gap is explained
 * and the finding is a note, not a warning. Anything else stays a warning.
 */
export function explainCheckpointGap(
  derivedBytes: number, storedBytes: number, cfg: Record<string, unknown> | null | undefined,
  textCfg: Record<string, unknown> | null | undefined, bytesPerParam: number,
): string | null {
  if (!(storedBytes > derivedBytes)) return null;
  const tied = (textCfg?.tie_word_embeddings ?? cfg?.tie_word_embeddings) === true;
  const vocab = Number(textCfg?.vocab_size ?? cfg?.vocab_size);
  const hidden = Number(textCfg?.hidden_size ?? cfg?.hidden_size);
  if (!tied || !(vocab > 0) || !(hidden > 0)) return null;
  const head = vocab * hidden * bytesPerParam;
  if (Math.abs(derivedBytes + head - storedBytes) / storedBytes > PUBLISHED_WEIGHTS_TOLERANCE) return null;
  return `The config ties the embedding and the output head (tie_word_embeddings), so it describes one ${vocab.toLocaleString('en-US')} x ${hidden.toLocaleString('en-US')} matrix; the repo also stores lm_head separately, ${gbs(head / 1e9)} that the engine loads once. Expected, not a misread.`;
}
const STORED_FLOAT_BYTES: Record<string, number> = { F64: 8, F32: 4, F16: 2, BF16: 2 };

/**
 * The launch's environment first (serveEnv.ts): CUDA_VISIBLE_DEVICES is the GPU count the process sees,
 * and a variable that changes a prediction the check does not model takes that prediction out of the
 * report and says so, rather than leaving a number computed as if the variable were absent.
 */
export function checkServeConfig(input: ServeInput): ServeReport {
  const env = input.args.env;
  if (!env || !Object.keys(env).length) return checkServeConfigCore(input);
  const lc = input.engine === 'llamacpp';
  const givenVersion = input.engineVersion != null ? readEngineVersion(input.engineVersion) : null;
  const ver = lc ? null : (givenVersion ?? readEngineVersion(input.engine === 'vllm' ? ASSUMED_VLLM_VERSION : ASSUMED_SGLANG_VERSION));
  const onGpu = input.gpu != null || input.gpuMemGiB != null;
  const effects = launchEnvEffects(input.engine, env, ver, !!givenVersion, onGpu);
  const vis = visibleGpus(effects);
  const r = checkServeConfigCore(vis != null ? { ...input, gpus: vis } : input);
  const skipped = [...r.skipped];
  let findings = r.findings;
  let memory = r.memory;
  if (effects.some((e) => e.name === 'VLLM_USE_V1' && e.effect === 'not-modelled')) {
    memory = null;
    findings = findings.filter((f) => f.area !== 'memory' || f.severity === 'block');
    skipped.push({ check: 'memory', reason: 'VLLM_USE_V1=0 selects the V0 engine, whose KV cache sizing is not modelled: no KV capacity or concurrency is predicted, and a memory warning or pass computed for V1 is not reported. A memory refusal is kept: without the separate sliding-window pool V1 has, V0 does not fit more than V1 does.' });
  }
  if (effects.some((e) => /ALLOW_(LONG_MAX_MODEL|OVERWRITE_LONGER_CONTEXT)_LEN$/.test(e.name) && e.effect === 'modelled')) {
    findings = findings.map((f) => (f.rule === 'context-over-derived' && f.severity === 'block'
      ? { ...f, severity: 'warn' as const, title: `${f.title} (the environment lets the engine start anyway)`, detail: 'The engine starts because the environment allows a length past the derived maximum; positions past the trained length are extrapolated, and quality there is not something the config vouches for.' }
      : f));
  }
  for (const e of effects) if (e.effect === 'not-modelled') skipped.push({ check: `environment ${e.name}`, reason: e.what });
  return { ...r, findings, memory, skipped, environment: effects };
}

function checkServeConfigCore(input: ServeInput): ServeReport {
  const { engine, args, model } = input;
  const config = input.config ?? null;
  const checked: string[] = [];
  const skipped: ServeReport['skipped'] = [];
  const findings: ServeFinding[] = [];
  const add = (f: ServeFinding) => findings.push(f);
  const comps = model.components ?? [];
  // A multimodal config's graph holds the vision / audio tower before the
  // language model, so the first attention layer, the first learned position
  // table and the first FFN in it are the tower's. Every engine check here is
  // about the language model: read its geometry from the text config.
  const tc = config ? textConfigOf(config) : null;
  const multimodal = !!config && !!tc && (tc !== config || config.vision_config != null || config.audio_config != null || config.thinker_config != null);
  const geo = multimodal ? textGeometry(tc!, geometryOf(model)) : geometryOf(model);
  // DeepSeek-V4.1's attention caches one record per token with num_kv_heads 1 on every rank (MLA-style), whatever num_key_value_heads says.
  const hasMla = comps.some(c => c.type === 'mla') || (multimodal && (posInt(tc!.kv_lora_rank) != null || Array.isArray(tc!.compress_ratios)));
  const learned = multimodal
    ? /^(opt|gpt2|gpt_bigcode|gptj|gpt_neo)$/.test(String(tc!.model_type ?? ''))
    : comps.some(c => c.type === 'learnedPositionalEmbedding' || c.type === 'positionalEncoding');
  const card: GpuHardware | null = input.gpu != null || input.gpuMemGiB != null ? resolveServeGpu(input.gpu, input.gpuMemGiB) : null;
  const sm = card ? smOfCard(card.id) : null;
  const lc = engine === 'llamacpp';

  const tp = lc ? 1 : Math.max(1, args.tp ?? 1);
  const pp = lc ? 1 : Math.max(1, args.pp ?? 1);
  const dp = lc ? 1 : Math.max(1, args.dp ?? 1);
  const ep = !lc && args.expertParallel === true;
  const world = tp * pp * dp;
  const gpus = input.gpus ?? (lc ? 1 : world);
  const modelType = String(config?.model_type ?? '');
  const ident = `${modelType} ${input.modelId ?? ''} ${model.name ?? ''}`;
  const ckpt = checkpointQuant(config);

  // Engine release: the version-gated defaults and the generated tables key on it.
  const defaultsAssumed: string[] = [];
  const givenVersion = input.engineVersion != null ? readEngineVersion(input.engineVersion) : null;
  const ver = lc ? null : (givenVersion ?? readEngineVersion(engine === 'vllm' ? ASSUMED_VLLM_VERSION : ASSUMED_SGLANG_VERSION)!);
  const versionLabel = lc ? null : `${engine === 'vllm' ? 'vLLM' : 'SGLang'} ${givenVersion ? input.engineVersion : (engine === 'vllm' ? ASSUMED_VLLM_VERSION : ASSUMED_SGLANG_VERSION)}`;
  if (!lc && !givenVersion) defaultsAssumed.push(`${versionLabel} (no --${engine}-version given; the newest release the tables were read from)`);
  const vllmDefaults = engine === 'vllm' && card && ver ? vllmVersionDefaults(ver, card, pp) : null;
  if (vllmDefaults) {
    const sizedLater = vllmDefaults.extensibleKv && args.kvCacheMemoryBytes == null && !(args.flags ?? []).includes('--no-enable-extensible-kv-cache');
    if (args.gpuMemoryUtilization == null) defaultsAssumed.push(sizedLater
      ? `gpu_memory_utilization ${vllmDefaults.gpuMemoryUtilization}, the sizing before 0.34.0 (vLLM >= 0.34.0 defaults to 1.0 and sizes the KV cache after warmup; expect more than this estimate)`
      : `gpu_memory_utilization ${vllmDefaults.gpuMemoryUtilization} (vLLM ${vllmDefaults.gpuMemoryUtilization === 0.92 ? '>= 0.20.0' : '< 0.20.0'} default)`);
    if (args.blockSize == null && vllmDefaults.defaultBlockSize != null) defaultsAssumed.push(`block size ${vllmDefaults.defaultBlockSize} (vLLM >= 0.34.0 default; 16 before)`);
    defaultsAssumed.push(`CUDA graph memory ${vllmDefaults.cudaGraphsCounted ? (args.enforceEager ? 'none (--enforce-eager)' : 'taken from the KV budget (vLLM >= 0.20.0)') : 'not taken from the KV budget (vLLM < 0.20.0)'}`);
    if (args.maxNumBatchedTokens == null) defaultsAssumed.push(`max_num_batched_tokens ${vllmDefaults.maxNumBatchedTokens} (vllm serve default on ${card!.label})`);
    if (args.maxNumSeqs == null) defaultsAssumed.push(`max_num_seqs ${vllmDefaults.maxNumSeqs} (vllm serve default on ${card!.label})`);
  }
  const sglMib = card ? (/@/.test(card.id) ? Math.round(cardTotalGiB(card.id, card.memoryGB).gib * 1024 + TORCH_GAP_MIB) : (CARD_NVSMI_MIB[card.id]?.mib ?? card.memoryGB * 1024)) : null;
  const sglDefault = engine === 'sglang' && sglMib != null ? sglangMemoryDefaults({
    gpuMemMiB: sglMib, tp, pp, chunkedPrefill: args.chunkedPrefillSize, maxRunningRequests: args.maxNumSeqs, mla: hasMla || posInt(config ? textConfigOf(config).kv_lora_rank : null) != null,
    dpAttention: args.dpAttention ? dp : undefined, deepep: args.deepep, disableCudaGraph: args.enforceEager, modelPath: args.model ?? input.modelId,
  }) : null;
  if (sglDefault) {
    if (args.memFractionStatic == null) defaultsAssumed.push(`mem_fraction_static ${sglDefault.memFractionStatic} (SGLang's own formula on a ${sglMib} MiB card)`);
    if (args.chunkedPrefillSize == null) defaultsAssumed.push(`chunked_prefill_size ${sglDefault.chunkedPrefill} (SGLang tier default)`);
  }

  // ── 1. Parallel legality ──────────────────────────────────────────────────
  if (lc) {
    skipped.push({ check: 'parallel', reason: 'llama.cpp splits whole layers (and their KV) across GPUs by default (--split-mode layer), so no head or width divisibility applies.' });
  } else {
    // One list of legal TP sizes for every TP fix below (see legalTpSizes).
    const vcTp = (config?.vision_config ?? null) as Record<string, unknown> | null;
    const vHeadsTp = vcTp ? (posInt(vcTp.num_heads) ?? posInt(vcTp.num_attention_heads)) : null;
    const splitFfnTp = geo.numExperts == null || !ep;
    // Quantization groups vs the TP split (quantGroupSplit.ts). Read for vLLM only: its loaders are the ones read.
    const grouping = engine === 'vllm' && tc ? quantGroupingOf(config, tc) : { kind: 'none' as const };
    const qSplitRead = grouping.kind === 'grouped' ? quantSplitsOf(tc!, grouping.g, { expertParallel: ep }) : null;
    const qCertain = grouping.kind === 'grouped' && qSplitRead ? certainSplits(qSplitRead, grouping.g) : [];
    const legal = legalTpSizes({
      numHeads: geo.numHeads ?? null,
      numKVHeads: !hasMla ? geo.numKVHeads ?? null : null,
      visionHeads: args.mmEncoderTpMode === 'data' ? null : vHeadsTp,
      ffn: splitFfnTp ? geo.ffn ?? null : null,
      blockN: splitFfnTp ? ckpt.blockN ?? null : null,
      quantSplits: qCertain,
    });
    const legalText = legal.length ? legal.join(', ') : 'none up to 8';
    checked.push('gpu-count');
    if (input.gpus != null && world > input.gpus) {
      add({ rule: 'world-over-gpus', area: 'parallel', severity: 'block', title: `TP ${tp} x PP ${pp} x DP ${dp} = ${world} GPUs, but ${input.gpus} are available`,
        detail: `The engine needs one GPU per rank; with ${input.gpus} it fails to place the workers (or waits for them).`,
        fix: `Make TP x PP x DP at most ${input.gpus}${input.gpus % (tp * pp) === 0 ? ` (e.g. DP ${input.gpus / (tp * pp)})` : ''}.` });
    } else if (input.gpus != null && world < input.gpus) {
      add({ rule: 'gpus-idle', area: 'parallel', severity: 'info', title: `${input.gpus - world} of ${input.gpus} GPUs are not used by TP x PP x DP = ${world}`,
        detail: 'The engine only starts as many ranks as the product of the parallel sizes.',
        fix: input.gpus % (tp * pp) === 0 ? `Add DP ${input.gpus / (tp * pp)} to use them as replicas.` : 'Change the parallel sizes to use every GPU, or launch on fewer.' });
    }
    if (geo.numHeads != null) {
      checked.push('tp-heads');
      if (geo.numHeads % tp !== 0) {
        add({ rule: 'tp-heads', area: 'parallel', severity: 'block', title: `TP ${tp} does not divide ${geo.numHeads} attention heads`,
          detail: `${engine === 'vllm' ? 'vLLM' : 'SGLang'} gives each TP rank whole heads and asserts the division at load ("Total number of attention heads (${geo.numHeads}) must be divisible by tensor parallel size (${tp})").`,
          fix: `Use a TP size that passes every TP rule for this model: ${legalText}.` });
      }
      if (!hasMla && geo.numKVHeads != null) {
        checked.push('tp-kv-heads');
        if (geo.numKVHeads % tp !== 0) {
          if (tp % geo.numKVHeads === 0) {
            add({ rule: 'tp-kv-replicated', area: 'parallel', severity: 'warn', title: `TP ${tp} is past ${geo.numKVHeads} KV heads: each KV head is replicated ${tp / geo.numKVHeads}x`,
              detail: `It starts, but every GPU stores a full KV head, so the KV cache per GPU stops shrinking at TP ${geo.numKVHeads}: the extra ranks hold copies, not more sequences.`,
              fix: `TP ${geo.numKVHeads} with DP ${tp / geo.numKVHeads} serves more sequences on the same GPUs, if the weights fit at TP ${geo.numKVHeads}.` });
          } else {
            add({ rule: 'tp-kv-heads', area: 'parallel', severity: 'block', title: `TP ${tp} neither divides nor is a multiple of ${geo.numKVHeads} KV heads`,
              detail: 'Grouped-query attention needs whole KV heads per rank or an exact replication factor; the engine asserts this at load.',
              fix: `Use a TP size that passes every TP rule for this model: ${legalText}.` });
          }
        }
      }
    } else skipped.push({ check: 'tp-heads', reason: 'no attention layer with a head count in the graph.' });

    // Vision tower heads. vLLM's Qwen2.5-VL, Qwen3-VL and SigLIP attention
    // split the tower's heads across TP ranks with dist_utils.divide, which
    // asserts "{} is not divisible by {}" at load, unless the tower runs
    // data-parallel (--mm-encoder-tp-mode data). The language model can be
    // fine at a TP size the tower is not (vllm-project/vllm#55517: TP 3).
    const vc = (config?.vision_config ?? null) as Record<string, unknown> | null;
    const vHeads = vc ? (posInt(vc.num_heads) ?? posInt(vc.num_attention_heads)) : null;
    if (vHeads != null && tp > 1) {
      checked.push('tp-vision-heads');
      const dataMode = args.mmEncoderTpMode === 'data';
      if (!dataMode && vHeads % tp !== 0) {
        const known = engine === 'vllm' && /^(qwen2_vl|qwen2_5_vl|qwen3_vl|qwen3_vl_moe|gemma3|paligemma|idefics3|smolvlm)$/.test(modelType);
        add({ rule: 'tp-vision-heads', area: 'parallel', severity: known ? 'block' : 'warn',
          title: `TP ${tp} does not divide the vision tower's ${vHeads} attention heads`,
          detail: `${known ? 'vLLM splits this tower\'s heads across TP ranks and asserts the division at load ("' + vHeads + ' is not divisible by ' + tp + '"), even when the language model\'s heads divide.' : 'Engines that shard the vision tower with the language model split its heads across TP ranks and assert the division at load; whether this architecture does depends on the engine\'s implementation.'}`,
          fix: `${engine === 'vllm' ? 'Add --mm-encoder-tp-mode data (the tower runs whole on every rank, which costs its weights once per GPU), or use' : 'Use'} a TP size that passes every TP rule for this model: ${legalText}.`,
          source: 'vllm/model_executor/models/qwen2_5_vl.py, qwen3_vl.py, siglip.py (vllm-project/vllm@9499c949): num_heads divided by the TP size unless the ViT runs data-parallel; vllm-project/vllm#55517' });
      }
    }

    if (geo.ffn != null && tp > 1) {
      checked.push('tp-ffn');
      const moeNoEp = geo.numExperts != null && !ep;
      const what = geo.numExperts != null ? 'expert FFN width' : 'FFN width';
      const splitFfn = geo.numExperts == null || moeNoEp;
      if (splitFfn && geo.ffn % tp !== 0) {
        add({ rule: 'tp-ffn', area: 'parallel', severity: 'block', title: `TP ${tp} does not divide the ${what} ${geo.ffn}`,
          detail: 'Column-parallel linears split the intermediate dimension evenly across ranks and assert the division.',
          fix: `Use a TP size that passes every TP rule for this model: ${legalText}${geo.numExperts != null ? '; or enable expert parallelism so experts stay whole' : ''}.` });
      } else if (splitFfn && ckpt.blockN != null && (geo.ffn / tp) % ckpt.blockN !== 0) {
        add({ rule: 'tp-quant-block', area: 'parallel', severity: 'block', title: `TP ${tp} leaves ${geo.ffn / tp} columns of the ${what} per rank, not a multiple of the checkpoint's ${ckpt.blockN}-wide quant block`,
          detail: `The checkpoint is block-quantized (weight_block_size [${ckpt.blockN}, ...]); each rank's slice must hold whole blocks, and vLLM refuses at load ("... is not divisible by weight quantization block_n = ${ckpt.blockN}").`,
          fix: `Use a TP size where ${geo.ffn} / TP is a multiple of ${ckpt.blockN} and every other TP rule passes: ${legalText}${geo.numExperts != null ? '; or enable expert parallelism so experts stay whole' : ''}.`, source: 'Qwen deployment docs, vLLM FP8 troubleshooting: the same block_n = 128 error, fixed by lower TP or expert parallelism (qwen.readthedocs.io/en/latest/deployment/vllm.html)' });
      }
    }

    if (tp > 1 && engine === 'sglang' && config && quantGroupingOf(config, tc).kind !== 'none') {
      skipped.push({ check: 'tp-quant-group', reason: "the checkpoint is group- or block-quantized, and whether SGLang's loader splits a quantization group across TP ranks is not read here." });
    } else if (tp > 1 && grouping.kind === 'unreadable') {
      skipped.push({ check: 'tp-quant-group', reason: `quantization groups against TP ${tp}: ${grouping.reason}` });
    } else if (tp > 1 && grouping.kind === 'grouped' && qSplitRead) {
      checked.push('tp-quant-group');
      const g = grouping.g;
      const blockFired = findings.some(f => f.rule === 'tp-quant-block');
      // tp-quant-block already refuses the FFN split against weight_block_size[0]; do not say it twice.
      const dupOfBlock = (s: QuantSplit) => blockFired && s.unitWidth === 1 && s.units === geo.ffn;
      const broken: QuantSplit[] = [];
      for (const s of qSplitRead.splits) {
        if (!splitBreaks(s, tp) || dupOfBlock(s)) continue;
        const touching = excludesTouching(kindOf(s.layer), g.exclude);
        if (touching.length) {
          skipped.push({ check: `tp-quant-group ${s.layer}`, reason: `TP ${tp} leaves ${perRank(s, tp)} ${s.axis} columns of ${s.layer} per rank, not a multiple of ${s.multiple}, but the checkpoint's ignore list (${touching.slice(0, 2).map(t => `"${t}"`).join(', ')}${touching.length > 2 ? `, ${touching.length - 2} more` : ''}) may keep it unquantized.` });
        } else broken.push(s);
      }
      for (const u of qSplitRead.unread) {
        if (!u.split || splitBreaks(u.split, tp)) skipped.push({ check: `tp-quant-group ${u.layer}`, reason: u.reason });
      }
      if (broken.length) {
        const legalQ = legalText;
        const first = broken[0];
        const pr = (s: QuantSplit) => perRank(s, tp)!;
        const line = (s: QuantSplit) => `${s.layer} ${s.width} ${s.axis === 'input' ? 'input' : 'output'} columns / TP ${tp} = ${pr(s)} per rank, ${(pr(s) / s.multiple).toFixed(2).replace(/\.?0+$/, '')} ${s.multiple}-wide ${s.axis === 'input' && g.blockN == null ? 'groups' : 'blocks'}`;
        const silent = g.fp4 && broken.some(s => s.axis === 'input' && (s.expert || g.label.startsWith('compressed-tensors')));
        const expertBroken = broken.some(s => s.expert);
        add({ rule: 'tp-quant-group', area: 'parallel', severity: 'block',
          title: `TP ${tp} leaves ${pr(first)} ${first.axis} columns of ${first.layer} per rank, not a multiple of the checkpoint's ${first.multiple}-wide quantization ${g.blockN == null ? 'group' : 'block'}${broken.length > 1 ? ` (and ${broken.length - 1} more split layer${broken.length === 2 ? '' : 's'})` : ''}`,
          detail: `The checkpoint is ${g.label}, read from ${g.readFrom}: one scale per ${g.blockN == null ? `${g.groupK} input columns` : `${g.blockN}x${g.groupK} tile`}. Tensor parallelism gives each rank a contiguous slice of every split layer, so a slice boundary here falls inside a scale group: ${broken.map(line).join('; ')}. ${silent
            ? 'For NVFP4 and MXFP4 under compressed-tensors, and the NVFP4 MoE down projection, vLLM loads this without an error and every rank after the first multiplies its codes by other groups\' scales: vllm-project/vllm#66211 measured GSM8K 24.3% at TP 4 and 1.4% at TP 8 on RedHatAI/gemma-4-26B-A4B-it-NVFP4, with no warning. Other kernels refuse the same shapes at load (#49949: "size_k = 256, is not divisible by b_scales.size(1) = 15").'
            : 'vLLM refuses the shard at load ("Weight input_size_per_partition=... is not divisible by group_size=...", "The input size is not aligned with the quantized weight shape", or "... is not divisible by weight quantization block_k / block_n").'}`,
          fix: `Use a TP size where every split layer holds whole groups and every other TP rule passes: ${legalQ}${expertBroken ? '; or enable expert parallelism so experts stay whole' : ''}.`,
          source: 'vllm-project/vllm#66211 (silent, compressed-tensors NVFP4 / MXFP4 row-parallel and NVFP4 MoE w2); #49949 (Marlin refusal); vllm/distributed/utils.py verify_group_size_divides_partition; vllm/model_executor/layers/quantization/utils/fp8_utils.py validate_fp8_block_shape (vllm-project/vllm@94e09ea83c)' });
      }
    }

    const ratios = tc && Array.isArray(tc.compress_ratios) ? (tc.compress_ratios as unknown[]).map(x => Number(x) || 0) : null;
    const nLayers = tc ? posInt(tc.num_hidden_layers) : null;
    if (ratios && nLayers && pp > 1) {
      checked.push('pp-kv-sharing');
      // vLLM get_pp_indices: even split, the remainder added to the stages before the last.
      const parts = Array.from({ length: pp }, () => Math.floor(nLayers / pp));
      for (let i = 2; i < (nLayers % pp) + 2; i++) parts[pp - i] += 1;
      const stageOf: number[] = [];
      parts.forEach((n, st) => { for (let k = 0; k < n; k++) stageOf.push(st); });
      const srcs = (k: string) => (Array.isArray(tc![k]) ? (tc![k] as unknown[]).map(Number) : []);
      const kvS = srcs('kv_source_layer_ids'), ixS = srcs('index_source_layer_ids');
      const split = [] as number[];
      for (let i = 0; i < nLayers; i++) {
        if (!(ratios[i] > 0)) continue;
        for (const list of [kvS, ixS]) {
          const below = list.filter(x => x <= i);
          if (below.length && stageOf[Math.max(...below)] !== stageOf[i]) { split.push(i); break; }
        }
      }
      if (split.length) {
        add({ rule: 'pp-kv-sharing', area: 'parallel', severity: 'block', title: `PP ${pp} puts ${split.length} compressed-attention layer${split.length === 1 ? '' : 's'} on a different stage from the layer that owns their cache (first: layer ${split[0]})`,
          detail: `${modelType} layers read the compressed KV and indexer caches of the nearest kv / index source layer below them; vLLM refuses a pipeline split that separates the two ("PP splits inside a v4.1 kv-sharing group are not supported"). Stages here: ${parts.join(' / ')} layers.`,
          fix: 'Use a PP size whose stage boundaries fall on source layers, or TP / EP instead of PP.', source: 'vllm-project/vllm vllm/models/deepseek_v41/attention.py' });
      }
    }

    if (geo.numExperts != null) {
      checked.push('expert-parallel');
      if (ep) {
        const epSize = engine === 'vllm' ? tp * dp : (args.epSize ?? tp);
        if (geo.numExperts % epSize !== 0) {
          add({ rule: 'ep-uneven', area: 'parallel', severity: 'warn', title: `${geo.numExperts} experts over EP ${epSize} is not even`,
            detail: `${engine === 'vllm' ? 'vLLM sets EP = TP x DP and' : 'The engine'} gives some ranks one more expert than others, so the busiest rank sets the pace and holds the most weights.`,
            fix: `Choose TP x DP dividing ${geo.numExperts}.` });
        }
        if (engine === 'sglang' && args.epSize != null && tp % args.epSize !== 0) {
          add({ rule: 'ep-tp', area: 'parallel', severity: 'block', title: `SGLang EP ${args.epSize} does not divide TP ${tp}`,
            detail: 'SGLang carves the expert-parallel group out of the tensor-parallel ranks.', fix: `Use an EP size dividing ${tp}.` });
        }
      } else if (tp >= 4) {
        add({ rule: 'moe-no-ep', area: 'parallel', severity: 'info', title: `MoE with ${geo.numExperts} experts at TP ${tp} without expert parallelism`,
          detail: `Every expert is split ${tp} ways, so each rank multiplies ${geo.ffn != null ? `${geo.ffn / tp}-wide` : 'thin'} expert slices and all-reduces after every MoE layer. Expert parallelism keeps experts whole and sends tokens to them instead.`,
          fix: engine === 'vllm' ? 'Try --enable-expert-parallel (EP = TP x DP) and compare throughput.' : 'Try --ep-size equal to TP and compare throughput.' });
      }
    } else if (ep) {
      add({ rule: 'ep-dense', area: 'parallel', severity: 'warn', title: 'Expert parallelism on a model with no MoE layer',
        detail: 'There are no experts to distribute; the flag does nothing here.', fix: 'Drop the expert-parallel flag.' });
    }
  }

  // ── 2. Context ────────────────────────────────────────────────────────────
  const graphMax = (() => {
    const lp = comps.find(c => c.type === 'learnedPositionalEmbedding' || c.type === 'positionalEncoding');
    const e = comps.find(c => c.type === 'embedding');
    return posInt(lp?.params?.maxLen) ?? posInt(e?.params?.maxSeqLen);
  })();
  let ropeOverride = args.ropeScaling;
  if (lc && (args.ropeScale != null || args.ropeScalingType != null) && String(args.ropeScalingType ?? 'linear') !== 'none') {
    ropeOverride = { rope_type: args.ropeScalingType ?? 'linear', factor: args.ropeScale ?? 1, ...(args.yarnOrigCtx ? { original_max_position_embeddings: args.yarnOrigCtx } : {}) };
  }
  const maxLenRule = maxLenRuleFor(lc ? 'llamacpp' : engine, ver);
  const derived = derivedMaxLen(multimodal ? textLengthConfig(tc!) : config, ropeOverride, args.maxPositionOverride, multimodal ? null : graphMax, maxLenRule);
  let servedLen: number | null = null;
  let servedLenSource = '';
  let kvTokensAllocated: number | null = null;
  if (lc) {
    const total = args.ctxSize && args.ctxSize > 0 ? args.ctxSize : derived.native;
    const slots = args.nParallel ?? 1;
    const unified = args.kvUnified ?? (args.nParallel == null);
    kvTokensAllocated = total;
    servedLen = total == null ? null : unified ? total : Math.floor(total / slots);
    servedLenSource = args.ctxSize && args.ctxSize > 0
      ? (unified ? `-c ${args.ctxSize} (one unified KV buffer, so one sequence may use all of it)` : `-c ${args.ctxSize} split over --parallel ${slots} slots = ${servedLen} per sequence`)
      : `-c 0: the model's training context${unified ? '' : `, split over ${slots} slots`}`;
  } else if (args.maxModelLen != null) {
    servedLen = args.maxModelLen;
    servedLenSource = engine === 'vllm' ? `--max-model-len ${args.maxModelLen}` : `--context-length ${args.maxModelLen}`;
  } else {
    servedLen = derived.len;
    servedLenSource = 'not set: the engine derives it from the config';
  }

  if (servedLen != null && derived.native != null) {
    checked.push('context');
    const limitName = engine === 'vllm' ? 'VLLM_ALLOW_LONG_MAX_MODEL_LEN=1' : 'SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1';
    if (learned && servedLen > derived.native) {
      add({ rule: 'context-over-learned', area: 'context', severity: 'block', title: `Serving ${servedLen} tokens on a ${derived.native}-row learned position table`,
        detail: `Positions past ${derived.native - 1} index outside the table: the first long request crashes (or, if the engine clamps, attends with wrong positions). Rope scaling does not apply to learned positions.`,
        fix: `Serve at most ${derived.native} tokens.` });
    } else if (derived.len != null && servedLen > derived.len) {
      const ropeSet = derived.rope != null;
      add({ rule: 'context-over-derived', area: 'context', severity: lc ? 'warn' : 'block',
        title: `Served length ${servedLen} is past the model's ${ropeSet ? `rope-scaled ${derived.len}` : `${derived.len}-token`} context`,
        detail: lc
          ? `llama.cpp runs past n_ctx_train with a warning; rotary positions keep computing, and quality past the trained length is not something the config vouches for.`
          : `The engine refuses to start ("User-specified ${engine === 'vllm' ? 'max_model_len' : 'context_length'} (${servedLen}) is greater than the derived ${engine === 'vllm' ? 'max_model_len' : 'context_length'} (${derived.len})") unless ${limitName} is set, and with it set, positions past the trained length are extrapolated.`,
        fix: ropeSet && derived.scaledByFactor
          ? `Raise the rope factor to at least ${Math.ceil(servedLen / (posInt(derived.rope?.original_max_position_embeddings) ?? derived.native))}, or serve at most ${derived.len}.`
          : ropeSet && !lc
            ? `Serve at most ${derived.len}. ${engine === 'vllm' ? 'vLLM' : 'SGLang'} reads this rope type as already folded into max_position_embeddings, so a larger factor alone does not raise the limit; where the model card supports a longer context, override max_position_embeddings to it together with the factor.`
            : `Serve at most ${derived.len}, or add rope scaling where the model card supports it, with the card's own original length (e.g. ${engine === 'vllm' ? `--hf-overrides '{"rope_scaling":{"rope_type":"yarn","factor":F,"original_max_position_embeddings":N}${maxLenRule === 'vllm' ? `,"max_position_embeddings":${servedLen}` : ''}}'` : engine === 'sglang' ? `--json-model-override-args '{"rope_scaling":{"rope_type":"yarn","factor":F,"original_max_position_embeddings":N},"max_position_embeddings":${servedLen}}'` : '--rope-scaling yarn --rope-scale F --yarn-orig-ctx N'}, with N x F >= ${servedLen}; N is the native length the card states, which can be below max_position_embeddings${maxLenRule === 'vllm-legacy' || lc ? '' : `; this engine does not scale max_position_embeddings for YaRN, so it is raised in the same override`}).` });
    }
    if (ropeOverride && !config?.rope_scaling) {
      const type = String(ropeOverride.rope_type ?? ropeOverride.type ?? '');
      if (/yarn|linear|dynamic/.test(type)) {
        add({ rule: 'rope-static', area: 'context', severity: servedLen <= derived.native ? 'warn' : 'info',
          title: servedLen <= derived.native ? `Rope scaling (${type}) is set but the served length ${servedLen} is within the native ${derived.native}` : `Rope scaling (${type}, factor ${ropeOverride.factor}) applies to every request, short ones included`,
          detail: 'The scaling is static in these engines: the factor applies regardless of input length, which the Qwen model cards say can hurt quality on shorter texts.',
          fix: servedLen <= derived.native ? 'Drop the rope scaling; it buys nothing at this length.' : 'Keep it only on the deployment that needs the long context.',
          source: 'Qwen3 model card, "Processing Long Texts" (static YaRN note)' });
      }
    }
  } else skipped.push({ check: 'context', reason: derived.native == null ? 'the config states no maximum length (max_position_embeddings).' : 'no served length.' });

  // ── 3/4. dtype and quant ──────────────────────────────────────────────────
  const cfgDtype = normDtype(String(config?.torch_dtype ?? config?.dtype ?? tc?.torch_dtype ?? tc?.dtype ?? '')) ?? null;
  const flagDtype = normDtype(args.dtype);
  let dtype: 'bf16' | 'fp16' | 'fp32' = flagDtype && flagDtype !== 'auto' ? flagDtype : (cfgDtype && cfgDtype !== 'auto' ? cfgDtype : 'bf16');
  if (!lc && cfgDtype === 'fp32' && (flagDtype == null || flagDtype === 'auto')) {
    // --dtype auto never serves a float32 config in float32. vLLM (config/model.py
    // _resolve_auto_dtype): the platform's first supported dtype, bf16 on sm80+,
    // fp16 below, skipping fp16 for gemma2 / gemma3 / glm4 (fp32 is then all that
    // is left on those cards). SGLang (model_config.py): fp16, bf16 for Gemma.
    const fp16Unsafe = /^(gemma2|gemma3|gemma3_text|glm4)$/.test(modelType);
    dtype = engine === 'vllm' ? (sm == null || sm >= 80 ? 'bf16' : fp16Unsafe ? 'fp32' : 'fp16') : (/^gemma/.test(modelType) ? 'bf16' : 'fp16');
    defaultsAssumed.push(`dtype ${dtype}: the config says float32 and --dtype auto downcasts it (${engine === 'vllm' ? 'vLLM _resolve_auto_dtype' : 'SGLang _get_and_verify_dtype'})`);
  }
  if (flagDtype === 'fp32' && cfgDtype && cfgDtype !== 'fp32') { /* explicit upcast */ }
  const flagQuant = normalizeQuant(args.quantization);
  const quant = lc ? 'gguf' : (flagQuant ?? ckpt.method);
  const gguf = lc ? (input.gguf ?? null) : null;
  const ggufType = lc ? (gguf?.fileType && GGUF_BPW[gguf.fileType] != null ? gguf.fileType : gguf?.dominantType ?? ggufQuantOf(args.ggufFile)) : null;
  if (gguf) {
    checked.push('gguf-header');
    const cfgLayers = posInt(config ? textConfigOf(config).num_hidden_layers : null);
    if (cfgLayers != null && gguf.blockCount != null && gguf.blockCount !== cfgLayers) {
      add({ rule: 'gguf-config-mismatch', area: 'context', severity: 'warn', title: `The GGUF has ${gguf.blockCount} blocks; the config.json given has ${cfgLayers} layers`,
        detail: `The repo named for the config is not the one ${gguf.source} was converted from (or the file is a pruned / merged build), so the context, template and sampler checks read the wrong model.`,
        fix: 'Give the Hugging Face id the GGUF was converted from as the model.' });
    }
    if (gguf.contextLength != null && derivedMaxLenRaw(config) != null && gguf.contextLength !== derivedMaxLenRaw(config)) {
      add({ rule: 'gguf-context', area: 'context', severity: 'info', title: `The GGUF records a ${gguf.contextLength}-token training context (${gguf.arch}.context_length); config.json says ${derivedMaxLenRaw(config)}`,
        detail: 'llama.cpp reads the GGUF value (n_ctx_train), not config.json, for -c 0 and for its past-the-trained-length warning.', fix: '' });
    }
  }

  const exactVllm = !lc && engine === 'vllm' && args.quantization ? vllmAcceptsQuantFlag(ckpt.declared ?? null, args.quantization) : null;
  if (!lc && flagQuant && ckpt.method && (exactVllm === false || (exactVllm == null && flagQuant !== ckpt.method))) {
    const compatible = exactVllm == null && (flagQuant === 'marlin' && (ckpt.method === 'gptq' || ckpt.method === 'awq'));
    if (!compatible) {
      const stated = ckpt.declared && ckpt.declared !== String(ckpt.raw).toLowerCase() ? `${ckpt.declared} (${ckpt.raw} weights)` : ckpt.raw;
      add({ rule: 'quant-mismatch', area: 'quant', severity: 'block', title: `--quantization ${args.quantization} does not match the checkpoint's ${stated}`,
        detail: `config.json says quant_method ${ckpt.declared ?? ckpt.raw}; the engine refuses a different method ("Quantization method specified in the model config (${ckpt.declared ?? ckpt.raw}) does not match the quantization method specified in the \`quantization\` argument").${exactVllm === false ? ` vLLM compares the two names after asking each method whether it takes the checkpoint over; ${VLLM_QUANT_OVERRIDES_NOTE}` : ''}`,
        fix: 'Drop --quantization and let the engine read quantization_config, or point at an unquantized checkpoint.',
        source: VLLM_QUANT_VERIFY_SOURCE });
    }
  }

  if (sm == null) {
    skipped.push({ check: 'quant-support', reason: card ? `${card.label} is not a CUDA card with a compute capability in the table.` : 'no --gpu given.' });
  } else if (lc) {
    skipped.push({ check: 'quant-support', reason: 'llama.cpp\'s CUDA backend runs every GGUF type on these cards; support is not a per-architecture table.' });
  } else {
    checked.push('quant-support');
    // dtype vs card
    if (sm < BF16_MIN_SM && (flagDtype === 'bf16' || (flagDtype !== 'fp16' && flagDtype !== 'fp32' && cfgDtype === 'bf16'))) {
      if (flagDtype === 'bf16') {
        add({ rule: 'bf16-unsupported', area: 'quant', severity: 'block', title: `--dtype bfloat16 on ${card!.label} (sm${sm})`,
          detail: 'The card has no bf16 tensor cores and the engine refuses the explicit dtype.', fix: 'Use --dtype float16 (and check the model does not overflow in fp16), or a card at sm80 or newer.', source: BF16_SOURCE });
      } else {
        add({ rule: 'bf16-auto-cast', area: 'quant', severity: 'warn', title: `The checkpoint is bf16 and ${card!.label} (sm${sm}) has no bf16`,
          detail: 'With --dtype auto the engine casts to fp16 (older versions refuse). fp16 has a narrower range than bf16, and some models trained in bf16 overflow in it.', fix: 'Pass --dtype float16 knowingly and spot-check outputs, or use an sm80+ card.', source: BF16_SOURCE });
        dtype = 'fp16';
      }
    }
    // fp8 KV cache vs the card (vLLM, standard attention). Gated on the release that added Triton's explicit refusal.
    if (engine === 'vllm' && args.kvCacheDtype && /^fp8/i.test(args.kvCacheDtype) && !hasMla && (!ver || vAtLeast(ver, readEngineVersion(VLLM_KV_FP8_SINCE)!))) {
      if (sm < 80) {
        add({ rule: 'kv-fp8-unsupported', area: 'quant', severity: 'block', title: `--kv-cache-dtype ${args.kvCacheDtype} on ${card!.label} (sm${sm}): vLLM refuses it at startup`,
          detail: `Below sm80 neither FlashAttention nor FlashInfer is selected, so the attention backend is Triton, which raises "FP8 KV cache is not supported by the Triton attention backend ... native FP8 (fp8e4nv) requires SM89+" (vLLM ${VLLM_KV_FP8_SINCE} and later).`,
          fix: 'Drop --kv-cache-dtype (or pass float16, which the error itself suggests), or use a card at sm80 or newer.', source: VLLM_KV_FP8_SOURCE });
      } else if (sm < 89) {
        add({ rule: 'kv-fp8-backend', area: 'quant', severity: 'info', title: `--kv-cache-dtype ${args.kvCacheDtype} on ${card!.label} (sm${sm}) runs through FlashInfer`,
          detail: 'FlashAttention takes an fp8 KV cache only on sm90 / sm100 and Triton only from sm89, so vLLM selects FlashInfer here; forcing --attention-backend FLASH_ATTN or TRITON_ATTN with this cache fails at startup.',
          fix: '', source: VLLM_KV_FP8_SOURCE });
      }
    }
    if (quant != null) {
      const table = quantTableFor(engine as 'vllm' | 'sglang', ver);
      const rawMethod = (args.quantization ?? ckpt.raw ?? '').toLowerCase();
      // checkpointQuant names a compressed-tensors checkpoint by its weight scheme (fp8, nvfp4, int8); the engine registers it as compressed-tensors.
      const key = engineQuantKey(args.quantization ? rawMethod : (ckpt.declared === 'compressed-tensors' ? 'compressed-tensors' : ckpt.raw ?? null), args.quantization ? null : ((config?.quantization_config ?? null) as Record<string, unknown> | null));
      const where = (at: string | null) => (table && at ? `github.com/${table.repo}/blob/${table.commit.slice(0, 10)}/${at.replace('#L', '#L')}` : null);
      if (table && key) {
        // A checkpoint's gptq / awq loads through the marlin variant when the engine has one.
        const entry = table.methods[key.method] ?? (!args.quantization ? table.methods[`${key.method}_marlin`] : undefined);
        const label = `${engine === 'vllm' ? 'vLLM' : 'SGLang'} ${table.tag}`;
        const plugin = engine === 'vllm' ? VLLM_PLUGIN_MIGRATIONS[key.method] : undefined;
        if (plugin && ver && vAtLeast(ver, readEngineVersion(plugin.since)!)) {
          add({ rule: 'quant-method-plugin', area: 'quant', severity: 'warn', title: `${key.method} left vLLM's tree in ${plugin.since}: it loads only with ${plugin.plugin} installed`,
            detail: `${plugin.pr} moved it to an out-of-tree plugin; without the plugin the registry has no "${key.method}" and vLLM ${versionLabel?.replace('vLLM ', '')} refuses the model at load.`,
            fix: `uv pip install ${plugin.plugin}, or pin vLLM below ${plugin.since}.`, source: `github.com/vllm-project/vllm/pull/${plugin.pr.slice(1)}` });
        } else if (!entry) {
          add({ rule: 'quant-method-unknown', area: 'quant', severity: 'block', title: `${label} has no quantization method "${key.method}"`,
            detail: `The method registry at ${table.tag} (${Object.keys(table.methods).length} methods) does not list it, so the engine refuses it at load ("Invalid quantization method" / "Unknown quantization method").${engine === 'vllm' && /bitsandbytes|gguf/.test(key.method) ? ' vLLM removed it from the registry after 0.19.' : ''}`,
            fix: `Use a release that lists it (pass --${engine}-version to check another), or a checkpoint in a method this release lists.`,
            source: `github.com/${table.repo}/blob/${table.commit.slice(0, 10)}/${engine === 'vllm' ? 'vllm/model_executor/layers/quantization/__init__.py' : 'python/sglang/srt/layers/quantization/__init__.py'}` });
        } else {
          const scheme = key.scheme ? table.compressedTensorsSchemes[key.scheme] : null;
          const minSm = scheme?.minSm ?? entry.minSm;
          const at = scheme?.at ?? entry.at;
          if (minSm != null && sm < minSm) {
            add({ rule: 'quant-unsupported', area: 'quant', severity: 'block', title: `${key.method}${key.scheme ? ` (${key.scheme})` : ''} needs sm${minSm} on ${label}; ${card!.label} is sm${sm}`,
              detail: `${label}'s ${entry.cls}${key.scheme ? ` / ${key.scheme} scheme` : ''} declares get_min_capability() = ${minSm}; the engine compares it with the card at load and refuses below it.`,
              fix: `Use a card at sm${minSm} or newer, a different quantization, or the unquantized checkpoint.`, source: where(at) ?? undefined });
          } else {
            const row = QUANT_SUPPORT.find(r => r.method === quant);
            if (row && sm < row.nativeSm) {
              add({ rule: 'quant-fallback', area: 'quant', severity: 'warn', title: `${quant} on ${card!.label} (sm${sm}) is not native: it runs on a fallback kernel`,
                detail: `${label} accepts it here (minimum sm${minSm ?? '?'}), but native ${quant} kernels need sm${row.nativeSm}+. On this card it ${row.fallbackNote ?? 'runs on a slower path'}.`,
                fix: `Expect the memory saving and not the speedup; for native ${quant} use an sm${row.nativeSm}+ card.`, source: row.source });
            }
          }
          const other = quantTableFor(engine === 'vllm' ? 'sglang' : 'vllm', null);
          const oe = other?.methods[key.method];
          const oMin = key.scheme ? other?.compressedTensorsSchemes[key.scheme]?.minSm ?? oe?.minSm : oe?.minSm;
          if (other && oMin != null && minSm != null && oMin !== minSm && sm >= Math.min(oMin, minSm) && sm < Math.max(oMin, minSm)) {
            add({ rule: 'quant-engine-differs', area: 'quant', severity: 'info', title: `${key.method}${key.scheme ? ` (${key.scheme})` : ''} on sm${sm}: ${label} needs sm${minSm}, ${other.engine === 'vllm' ? 'vLLM' : 'SGLang'} ${other.tag} needs sm${oMin}`,
              detail: 'The two engines gate the same method at different compute capabilities, so a launch that loads on one is refused by the other on this card.',
              fix: 'Keep it in mind if the deployment moves engines.', source: [where(at), other && oe?.at ? `github.com/${other.repo}/blob/${other.commit.slice(0, 10)}/${oe.at}` : null].filter(Boolean).join('; ') });
          }
        }
      } else {
        const row = QUANT_SUPPORT.find(r => r.method === quant);
        if (!row) skipped.push({ check: 'quant-support', reason: `no support row for quant method "${quant}".` });
        else if (sm < row.fallbackSm) {
          add({ rule: 'quant-unsupported', area: 'quant', severity: 'block', title: `${quant} weights on ${card!.label} (sm${sm}): not supported`,
            detail: `${quant} needs sm${row.fallbackSm} or newer${row.nativeSm !== row.fallbackSm ? ` (sm${row.nativeSm} for the native kernels)` : ''}; the engine refuses at load.`,
            fix: `Use a ${quant === 'mxfp4' ? 'bf16 build of the model' : 'different quantization'} on this card, or an sm${row.fallbackSm}+ card.`, source: row.source });
        }
      }
    }
  }

  // ── 3. Memory ─────────────────────────────────────────────────────────────
  let memory: ServeMemory | null = null;
  if (!card) skipped.push({ check: 'memory', reason: 'no --gpu given.' });
  else if (servedLen == null) skipped.push({ check: 'memory', reason: 'no served length (set the max length, or give a config with max_position_embeddings).' });
  else {
    const peak = inferencePeakFor(model, { promptTokens: servedLen, genTokens: 0, batch: 1, precision: 'bf16' });
    const split = paramSplit(model);
    const sizeQuant = !lc && !flagQuant && ckpt.store === 'mxfp4' ? 'mxfp4' : quant;
    let w = gguf
      ? { bytes: gguf.tensorBytes, basis: `${gguf.tensorCount} tensors in the GGUF header, mostly ${gguf.dominantType ?? '?'}${gguf.fileType ? ` (file type ${gguf.fileType})` : ''}, summed at ggml's block sizes (${LLAMACPP_SRC} ggml-common.h); read from ${gguf.source}` }
      : weightBytes(visionKeptSplit(split, config, quant), DTYPE_BYTES[dtype], sizeQuant, ckpt.bits, engine, ggufType);
    const pub = input.publishedWeights ?? null;
    if (w && !lc && pub && pub.totalBytes > 0) {
      if (flagQuant && flagQuant !== ckpt.method && !(flagQuant === 'marlin' && (ckpt.method === 'gptq' || ckpt.method === 'awq'))) {
        skipped.push({ check: 'weights-vs-checkpoint', reason: `--quantization ${args.quantization} changes the weights at load, so the stored size says nothing about what is on the GPU.` });
      } else {
        checked.push('weights-vs-checkpoint');
        const dp = pub.dtypeParams ?? null;
        let loaded = pub.totalBytes;
        let how = `${(pub.totalBytes / 1e9).toFixed(1)} GB stored (${pub.source})`;
        if (quant == null && dp && Object.keys(dp).length && Object.keys(dp).every(k => k in STORED_FLOAT_BYTES)) {
          const n = Object.values(dp).reduce((a, b) => a + b, 0);
          const stored = Object.entries(dp).reduce((a, [k, v]) => a + v * STORED_FLOAT_BYTES[k], 0);
          loaded = n * DTYPE_BYTES[dtype];
          if (Math.abs(stored - loaded) > 0.01 * loaded) how = `${(n / 1e9).toFixed(2)}B stored parameters (${Object.keys(dp).join(', ')}, ${(stored / 1e9).toFixed(1)} GB on disk) loaded as ${dtype}, ${(loaded / 1e9).toFixed(1)} GB (${pub.source})`;
        }
        const off = w.bytes / loaded - 1;
        if (Math.abs(off) > PUBLISHED_WEIGHTS_TOLERANCE) {
          const why = quant == null && !gguf ? explainCheckpointGap(w.bytes, loaded, config, tc, DTYPE_BYTES[dtype]) : null;
          add({ rule: 'weights-vs-checkpoint', area: 'memory', severity: why ? 'info' : 'warn',
            title: `Weights read from config.json come to ${gbs(w.bytes / 1e9)}; the checkpoint itself is ${gbs(loaded / 1e9)} (${off > 0 ? '+' : ''}${(off * 100).toFixed(0)}%): memory below uses the checkpoint's size`,
            detail: `${why ? `${why} ` : ''}Derived: ${w.basis}. Published: ${how}${pub.saveFormat ? `, save_format ${pub.saveFormat}` : ''}. A gap past ${PUBLISHED_WEIGHTS_TOLERANCE * 100}% means the config does not describe the stored tensors the way this check reads them (a storage format the quantization_config does not name, modules kept 16-bit, a tower or expert set the reading missed). The published size counts every tensor in the repo, including any the engine skips (MTP layers, a speech talker), so for those it is an upper bound.`,
            fix: 'Nothing to change in the launch; the verdict below is sized on the published bytes.', source: pub.source });
          w = { bytes: loaded, basis: `the checkpoint's own size, ${how}; config.json alone gave ${gbs(w.bytes / 1e9)}` };
        } else {
          w = { ...w, basis: `${w.basis}; within ${Math.abs(off * 100).toFixed(1)}% of the checkpoint's ${gbs(loaded / 1e9)}` };
        }
      }
    }
    if (!peak || !w || !(split.total > 0)) {
      skipped.push({ check: 'memory', reason: !w && lc ? `the GGUF quant type is not readable from "${args.ggufFile ?? '(no -m)'}"; name the file with its type (e.g. model-Q4_K_M.gguf).` : 'the graph has no parameter count to size.' });
    } else {
      checked.push('memory');
      // KV cache dtype
      let kvBytes = dtype === 'fp32' ? 4 : 2;
      let kvName = dtype === 'fp32' ? 'fp32' : '16-bit';
      if (lc) {
        const k = GGUF_KV_BYTES[String(args.cacheTypeK ?? 'f16').toLowerCase()] ?? 2;
        const v = GGUF_KV_BYTES[String(args.cacheTypeV ?? 'f16').toLowerCase()] ?? 2;
        kvBytes = (k + v) / 2;
        kvName = `K ${args.cacheTypeK ?? 'f16'} / V ${args.cacheTypeV ?? 'f16'}`;
      } else if (args.kvCacheDtype && /fp8/i.test(args.kvCacheDtype)) {
        kvBytes = 1; kvName = args.kvCacheDtype;
      } else if (engine === 'vllm' && (!args.kvCacheDtype || args.kvCacheDtype === 'auto') && ckpt.kvDtype === 'fp8_e4m3') {
        // vLLM resolves auto to the checkpoint's kv_cache_quant_algo (vllm/utils/torch_utils.py resolve_kv_cache_dtype_string).
        kvBytes = 1; kvName = 'fp8_e4m3 (auto, from the checkpoint\'s kv_cache_quant_algo)';
      }
      // Per-GPU shares.
      let weightsPerGpu: number;
      let kvShare: number;
      let budgetGb: number;
      let fraction: number | null = null;
      if (lc) {
        const layers = posInt(config?.num_hidden_layers) ?? Math.max(1, comps.filter(c => /attention|mla/i.test(c.type)).length);
        const ngl = args.nGpuLayers;
        const onGpu = ngl === 'all' || ngl === 'auto' || ngl == null ? 1 : Math.min(1, ngl / (layers + 1));
        weightsPerGpu = (w.bytes * onGpu) / gpus;
        kvShare = onGpu / gpus;
        budgetGb = card.memoryGB;
      } else {
        const expertBytesShare = split.expert > 0 ? (w.bytes * split.expert) / split.total : 0;
        const denseBytes = w.bytes - expertBytesShare;
        const expertWays = ep && engine === 'vllm' ? tp * dp * pp : tp * pp;
        weightsPerGpu = denseBytes / (tp * pp) + expertBytesShare / expertWays;
        kvShare = (hasMla ? 1 : (geo.numKVHeads ? Math.max(1 / tp, 1 / geo.numKVHeads) : 1 / tp)) / pp;
        fraction = engine === 'vllm' ? (args.gpuMemoryUtilization ?? 0.9) : (args.memFractionStatic ?? 0.88);
        budgetGb = card.memoryGB * fraction;
      }
      const kvPerTokGpu = (peak.kvBytesPerToken * kvBytes / 2) * kvShare;
      const statePerSeqGpu = (peak.stateBytesPerSequence) * kvShare;
      const weightsGb = weightsPerGpu / 1e9;
      const kvSeqGb = (kvPerTokGpu * servedLen + statePerSeqGpu) / 1e9;
      // llama.cpp allocates the whole -c context up front, so its "capacity" is what was asked for;
      // vLLM / SGLang fill whatever the budget leaves after the weights.
      const lcTokens = kvTokensAllocated ?? servedLen;
      const capGb = lc ? (kvPerTokGpu * lcTokens) / 1e9 : budgetGb - weightsGb;
      const tokenCapacity = lc ? lcTokens : capGb > 0 && kvPerTokGpu > 0 ? Math.floor((capGb * 1e9) / kvPerTokGpu) : 0;
      const conc = lc ? (args.kvUnified ?? (args.nParallel == null) ? Math.max(1, Math.floor(lcTokens / servedLen)) : (args.nParallel ?? 1)) : capGb > 0 && kvSeqGb > 0 ? capGb / kvSeqGb : 0;
      memory = {
        weightsBasis: w.basis,
        weightsGbTotal: w.bytes / 1e9,
        weightsGbPerGpu: weightsGb,
        budgetGbPerGpu: budgetGb,
        kvBytesPerTokenPerGpu: kvPerTokGpu,
        stateBytesPerSequencePerGpu: statePerSeqGpu,
        kvGbPerSequencePerGpu: kvSeqGb,
        kvCapacityGbPerGpu: Math.max(0, capGb),
        tokenCapacity,
        maxConcurrentFullLength: Math.floor(conc * 100) / 100,
        method: 'upper-bound',
        notCounted: [
          'the engine\'s activation reserve from its profiling run, CUDA graphs and communication buffers (they come out of the same budget, so capacity here is an upper bound)',
          'the card\'s real usable memory, which is below the nominal figure',
          ...(lc ? ['host RAM for layers left on the CPU'] : []),
        ],
      };
      const budgetWord = lc ? `${card.memoryGB} GB on the card` : `${card.memoryGB} GB x ${fraction} = ${gbs(budgetGb)}`;
      const shareWord = lc ? (gpus > 1 ? ` (layers split over ${gpus} GPUs)` : '') : ` after TP ${tp}${pp > 1 ? ` x PP ${pp}` : ''}${ep && split.expert > 0 ? ' with experts spread by EP' : ''}`;
      const layout = config ? kvLayoutFromConfig(config, { tp: lc ? 1 : tp, kvBytes: lc ? 2 : kvBytes, modelBytes: DTYPE_BYTES[dtype] }) : null;
      const eng = layout && config ? engineMemory({
        engine, args, card, config, layout, tp, pp, ep, servedLen, kvTokensAllocated, weightsPerGpuBytes: weightsPerGpu, weights: w,
        kvBytes, kvName, actBytes: DTYPE_BYTES[dtype], vllmDefaults, engineVersionTuple: ver, sglDefault, versionLabel, gpus, shareWord, usedGib: input.gpuMemUsedGiB,
      }) : null;
      if (eng) {
        memory = eng.memory;
        checked.push(...eng.checked);
        for (const f of eng.findings) add(f);
      } else if (lc) {
        const need = weightsGb + (kvPerTokGpu * (kvTokensAllocated ?? servedLen)) / 1e9;
        const ngl = args.nGpuLayers;
        if (need > budgetGb) {
          const explicitAll = ngl === 'all' || (typeof ngl === 'number' && ngl > 0);
          add({ rule: 'memory-over-card', area: 'memory', severity: explicitAll ? 'block' : 'warn',
            title: `Weights ${gbs(weightsGb)} + KV for ${kvTokensAllocated ?? servedLen} tokens ${gbs(need - weightsGb)} = ${gbs(need)} per GPU, over the ${card.label}`,
            detail: explicitAll
              ? 'llama.cpp allocates the whole -c context up front; with these layers forced onto the GPU the allocation fails at load.'
              : 'With -ngl auto llama.cpp keeps the layers that do not fit on the CPU, which runs, at CPU memory bandwidth for those layers.',
            fix: `Lower -c, quantize the cache (-ctk q8_0 -ctv q8_0 halves it), pick a smaller quant, or offload fewer layers.` });
        } else {
          checked.push('memory-fit');
        }
      } else if (weightsGb >= budgetGb) {
        add({ rule: 'weights-over-budget', area: 'memory', severity: 'block', title: `Weights alone are ${gbs(weightsGb)} per GPU${shareWord}, over the ${gbs(budgetGb)} budget`,
          detail: `Budget = ${budgetWord}. Weights: ${w.basis}. Nothing is left for the KV cache, so the engine fails at load.`,
          fix: `Raise TP (or PP), quantize the weights, or use a larger card.` });
      } else if (conc < 1) {
        add({ rule: 'kv-under-one-sequence', area: 'memory', severity: engine === 'vllm' ? 'block' : 'warn', title: `One ${servedLen}-token sequence needs ${gbs(kvSeqGb)} of KV per GPU; at most ${gbs(capGb)} is left`,
          detail: `Budget = ${budgetWord}; weights ${gbs(weightsGb)} per GPU${shareWord}. ${engine === 'vllm' ? 'vLLM checks at startup that one request at the full length fits the KV cache and refuses otherwise ("larger than the maximum number of tokens that can be stored in KV cache").' : 'The KV pool cannot hold one request at the full length, so the server starts and the longest requests it advertises cannot be scheduled.'} Capacity here is an upper bound: the engine's reserve comes out of it too.`,
          fix: `Serve at most ~${Math.floor(tokenCapacity / 1024) * 1024} tokens, raise ${engine === 'vllm' ? '--gpu-memory-utilization' : '--mem-fraction-static'}, use an fp8 KV cache (--kv-cache-dtype fp8), or raise TP.` });
      } else {
        checked.push('memory-fit');
        if (conc < 1.5) {
          add({ rule: 'kv-borderline', area: 'memory', severity: 'warn', title: `Only ~${conc.toFixed(1)} full-length sequences fit, before the engine's own reserve`,
            detail: `${gbs(capGb)} per GPU for KV against ${gbs(kvSeqGb)} per ${servedLen}-token sequence. The activation profile and CUDA graphs come out of the same budget, so this can fail the startup check that one full sequence fits.`,
            fix: `Leave more room: lower the max length, use an fp8 KV cache, or raise TP.` });
        }
        if (args.maxNumSeqs != null && args.maxNumSeqs > Math.floor(conc)) {
          add({ rule: 'seqs-over-capacity', area: 'memory', severity: 'warn', title: `${engine === 'vllm' ? '--max-num-seqs' : '--max-running-requests'} ${args.maxNumSeqs}, but at most ${Math.floor(conc)} sequences fit at the full ${servedLen} tokens`,
            detail: `KV capacity is at most ${tokenCapacity.toLocaleString('en-US')} tokens per replica (each GPU holds its share of every token; ${gbs(capGb)} at ${Math.round(kvPerTokGpu).toLocaleString('en-US')} bytes per token, ${kvName}). Shorter requests pack more, but once long ones arrive the engine preempts or queues past ~${Math.floor(conc)}; the batch size the flag promises is not there.`,
            fix: `Set the flag to what fits (${Math.max(1, Math.floor(conc))}), shorten the max length, use an fp8 KV cache, or add GPUs as DP replicas.` });
        }
        if (!findings.some(f => f.rule === 'seqs-over-capacity')) add({ rule: 'kv-capacity', area: 'memory', severity: 'info', title: `At most ${Math.floor(conc)} concurrent ${servedLen}-token sequences per replica (${tokenCapacity.toLocaleString('en-US')} KV tokens)`,
          detail: `Per GPU: budget ${budgetWord}; weights ${gbs(weightsGb)}${shareWord} (${w.basis}); KV ${Math.round(kvPerTokGpu).toLocaleString('en-US')} bytes per token (${kvName}${!hasMla && geo.numKVHeads && tp > geo.numKVHeads ? `, KV heads replicated past TP ${geo.numKVHeads}` : ''}${hasMla ? ', MLA latent cache is not split by TP' : ''}). Upper bound: the engine's reserve is not counted.`,
          fix: '' });
      }
    }
  }

  // ── 5. Template and generation defaults ────────────────────────────────────
  const template = chatTemplateOf(input);
  const haveTokenizerSide = input.tokenizerConfig != null || input.chatTemplateFile != null;
  if (!haveTokenizerSide && !args.chatTemplate) {
    skipped.push({ check: 'chat-template', reason: 'no tokenizer_config.json or chat_template.jinja was given (they are fetched for a Hugging Face id).' });
  } else {
    checked.push('chat-template');
    if (args.chatTemplate) {
      add({ rule: 'template-overridden', area: 'template', severity: 'info', title: `The chat template is replaced by ${args.chatTemplate}`,
        detail: `${template ? `The model ships its own template (hash ${templateHash(template)}); ` : ''}the override wins for every chat request. Nothing here renders the two, so whether they produce the same prompt is not checked.`,
        fix: 'Render one multi-turn conversation with tool calls through both and diff the prompts before serving.' });
    } else if (!template && pythonTokenizerOf(input.tokenizerConfig)) {
      // Qwen4: the tokenizer is Python in the repository and renders chat itself; the Jinja copy sits under
      // tokenizer-compat/. "Ships no template, the engine refuses chat" is wrong for an engine that supports the model.
      add({ rule: 'template-in-code', area: 'template', severity: 'info', title: `No Jinja chat template at the repository root: the tokenizer (${pythonTokenizerOf(input.tokenizerConfig)}) is Python in the repository and renders chat itself`,
        detail: 'An engine release that supports this model renders with its own implementation; an older one, or a client that calls apply_chat_template without trust_remote_code, has nothing to render with. Nothing here renders it, so the prompt is not checked.',
        fix: 'Serve it on an engine release that names this model in its notes, and pin the revision: the rendering code is whatever the repository holds at that commit.' });
    } else if (!template) {
      add({ rule: 'template-missing', area: 'template', severity: 'warn', title: 'The model ships no chat template',
        detail: 'Chat completions have nothing to render with: transformers 4.44+ no longer supplies a default, so vLLM and SGLang refuse /v1/chat/completions, and llama.cpp falls back to a generic format. Fine for a base model served on /v1/completions only.',
        fix: `Pass ${lc ? '--chat-template-file' : '--chat-template'} with the template the model was trained on, or serve completions only.` });
    }
    const effTemplate = args.chatTemplate ? null : template;
    if (effTemplate) {
      const addBos = input.tokenizerConfig?.add_bos_token === true;
      if (addBos && /bos_token/.test(effTemplate)) {
        add({ rule: 'bos-duplication', area: 'template', severity: 'info', title: 'The template inserts the BOS token and the tokenizer also adds one (add_bos_token: true)',
          detail: lc
            ? 'llama.cpp prints a warning and keeps both when a rendered prompt already starts with BOS; two BOS tokens shift every position the model saw in training.'
            : 'The chat path tokenizes the rendered template without special tokens, so chat is safe; a client that renders the template itself and posts to /v1/completions gets two BOS tokens.',
          fix: 'Render with the engine\'s chat endpoint, or tokenize client-rendered prompts with add_special_tokens=False.' });
      }
      const port = checkTemplatePortability(effTemplate, { bos_token: specialTokenText(input.tokenizerConfig?.bos_token), eos_token: specialTokenText(input.tokenizerConfig?.eos_token) });
      if (port.undefinedCalls.length) {
        const names = port.undefinedCalls.map(c => c.name);
        const failed = port.cases.filter(c => !c.ok && !c.raised).map(c => c.case);
        add({ rule: 'template-undefined-call', area: 'template', severity: 'warn',
          title: `The chat template calls ${names.join(', ')} but never defines ${names.length === 1 ? 'it' : 'them'}`,
          detail: `Requests that never reach the call render fine; the first one that does fails (Python Jinja2 raises UndefinedError, JavaScript renderers "Cannot call something that is not a function").${failed.length ? ` Rendered here with ${port.renderer}, the ${failed.join(', ')} case failed.` : ''} LM Studio's bundled Gemma 4 template shipped this way: plain chat worked and every request with tools[] failed (lmstudio-ai/lmstudio-bug-tracker#2012).`,
          fix: `Define ${names.length === 1 ? 'the macro' : 'the macros'} in the template, or pass ${lc ? '--chat-template-file' : '--chat-template'} with the model repo's own template at a revision that defines ${names.length === 1 ? 'it' : 'them'}.`,
          source: 'github.com/lmstudio-ai/lmstudio-bug-tracker/issues/2012' });
      } else if (lc && (!port.parsed || port.cases.some(c => !c.ok && !c.raised))) {
        const bad = port.cases.filter(c => !c.ok && !c.raised) as { case: string; message: string }[];
        add({ rule: 'template-subset-renderer', area: 'template', severity: 'info',
          title: port.parsed ? `A non-Python Jinja renderer (${port.renderer}) could not render the ${bad.map(c => c.case).join(', ')} case` : `A non-Python Jinja renderer (${port.renderer}) could not parse the template`,
          detail: `${port.parsed ? bad.map(c => `${c.case}: ${c.message}`).join('; ') : port.parseError}. llama.cpp's --jinja renderer is another Jinja subset; this is a sign the template leans on a Python-only filter or construct, not proof llama.cpp fails.`,
          fix: 'Render a request of this shape once against the llama.cpp server before routing traffic, or pass --chat-template-file with a template that avoids the construct.' });
      }
      if (!lc && port.toolResultDropped) {
        add({ rule: 'template-tool-parts-dropped', area: 'template', severity: 'warn',
          title: 'The template drops a tool result that arrives as a list of content parts',
          detail: `This template reads content parts for user turns, so vLLM's content-format auto-detection hands it parts, and SGLang does the same; its tool branch only writes a string. Rendered with ${port.renderer}, the tool result appears in the string form and is missing in the parts form, so the model never sees tool output and re-issues the same call. GLM-5.1 shipped this way until its 2026-04-16 template commit, which Z.ai asked every vLLM and SGLang deployment to pull; the Qwen3 family's 2025-05-19 tokenizer_config.json commit made the parts form render empty.`,
          fix: engine === 'vllm'
            ? 'Pass --chat-template-content-format string so vLLM hands the template a string, or pin a template revision whose tool branch handles content parts.'
            : 'Pin a template revision whose tool branch handles content parts, or configure the engine to pass tool content as a string.',
          source: 'huggingface.co/zai-org/GLM-5.1/discussions/26' });
      }
      // Llama 3.1's official template writes "Today Date: 26 Jul 2024" into every
      // system turn unless the caller passes date_string; it never calls strftime_now.
      const dateFallback = effTemplate.match(/set\s+date_string\s*=\s*["']([^"']{4,40})["']/);
      const datePassed = args.chatTemplateKwargs && 'date_string' in args.chatTemplateKwargs;
      if (dateFallback && !datePassed) {
        const usesClock = /strftime_now/.test(effTemplate);
        add({ rule: 'template-date-fallback', area: 'template', severity: 'info',
          title: `The template writes a fixed date ("${dateFallback[1]}") unless date_string is passed`,
          detail: usesClock
            ? `It calls strftime_now when the renderer provides it and falls back to "${dateFallback[1]}" when it does not, so the date the model sees depends on the engine.`
            : `It never reads the clock: every request that does not pass date_string tells the model today is ${dateFallback[1]}.`,
          fix: lc
            ? 'Pass date_string in the request\'s chat template kwargs, or --chat-template-file with a template that reads the date.'
            : `Pass date_string per request in chat_template_kwargs${engine === 'vllm' ? ', or set it with --default-chat-template-kwargs' : ''}.` });
      }
      const thinking = /<think>|enable_thinking|reasoning_content/.test(effTemplate);
      if (thinking && !lc && !args.reasoningParser) {
        add({ rule: 'reasoning-parser-missing', area: 'template', severity: 'info', title: 'The template has a thinking block and no --reasoning-parser is set',
          detail: 'The reasoning text comes back inside message.content instead of reasoning_content, which breaks clients that hide or strip it.',
          fix: `Add --reasoning-parser ${/qwen3/i.test(ident) ? 'qwen3' : /deepseek/i.test(ident) ? 'deepseek_r1' : '<family>'}.` });
      }
    }
  }
  // A revision pin vLLM does not honour everywhere (GHSA-3ww4-5jv9-j5gm, CVE-2026-47155; GHSA-hhv2-872h-628q,
  // CVE-2026-100653). Only on an engine version the caller gave: the assumed newest release is past both fixes,
  // and claiming a leak on a version nobody runs would be noise.
  if (engine === 'vllm' && args.revisionPins && givenVersion) {
    checked.push('revision-pin');
    const archs = Array.isArray(input.config?.architectures) ? (input.config!.architectures as unknown[]).map(String) : [];
    const residualArch = archs.find(a => /^(FunAudioChat|Tarsier2)/.test(a));
    if (!vAtLeast(givenVersion, [0, 22, 0])) {
      add({ rule: 'revision-pin-leak', area: 'template', severity: 'warn',
        title: `${versionLabel} does not apply the --revision pin to every file it loads`,
        detail: 'Before 0.22.0, vLLM resolved dynamic code, image processors, GGUF files, side weights and same-repository subfolder config from the repository\'s default revision even when --revision or --code-revision was set. A later push to the default branch can change what this deployment loads without changing the pin, so the pin is not an audit record of what runs.',
        fix: 'Upgrade to vLLM 0.22.0 or newer, or serve from a local snapshot downloaded at the pinned revision (hf download <repo> --revision <sha> --local-dir ...).',
        source: 'github.com/vllm-project/vllm/security/advisories/GHSA-3ww4-5jv9-j5gm' });
    } else if (residualArch && vAtLeast(givenVersion, [0, 22, 1]) && !vAtLeast(givenVersion, [0, 28, 0])) {
      add({ rule: 'revision-pin-leak', area: 'template', severity: 'warn',
        title: `${versionLabel} loads part of ${residualArch} outside the --revision pin`,
        detail: 'From 0.22.1 to before 0.28.0 the FunAudioChat processor and tokenizer and the Tarsier2 config are still read from the repository\'s default revision, so a later default-branch change can alter preprocessing or config under a pinned deployment.',
        fix: 'Upgrade to vLLM 0.28.0 or newer, or serve from a local snapshot downloaded at the pinned revision.',
        source: 'github.com/vllm-project/vllm/security/advisories/GHSA-hhv2-872h-628q' });
    }
  }
  if (!lc && args.enableAutoToolChoice && !args.toolCallParser) {
    checked.push('tool-parser');
    add({ rule: 'tool-parser-missing', area: 'template', severity: 'block', title: '--enable-auto-tool-choice without --tool-call-parser',
      detail: 'vLLM refuses to start: automatic tool choice needs a parser to turn the model\'s tool-call text into tool_calls.',
      fix: 'Add --tool-call-parser for this family (e.g. hermes for Qwen, llama3_json for Llama 3, kimi_k2, openai for gpt-oss).' });
  }

  // vLLM recipes (vllm-project/recipes): what the maintained launch for this model passes.
  if (engine === 'vllm') {
    const hit = findRecipe(input.modelId ?? args.model ?? null);
    if (!hit) skipped.push({ check: 'recipe', reason: `no vLLM recipe for "${input.modelId ?? args.model ?? '(no model id)'}" in the ${VLLM_RECIPES.count}-recipe index (vllm-project/recipes@${VLLM_RECIPES.commit.slice(0, 10)}).` });
    else {
      checked.push('recipe');
      const { id, recipe: rc, variant } = hit;
      const src = `github.com/vllm-project/recipes/blob/${VLLM_RECIPES.commit.slice(0, 10)}/${rc.file}`;
      const flags = new Set(args.flags ?? []);
      if (rc.minVllmVersion && ver && !vAtLeast(ver, readEngineVersion(rc.minVllmVersion)!)) {
        add({ rule: 'recipe-min-version', area: 'template', severity: 'warn', title: `The vLLM recipe for ${id} needs vLLM ${rc.minVllmVersion}; this launch assumes ${versionLabel}`,
          detail: 'min_vllm_version is the earliest release the recipe maintainers say supports the model; an older release may lack the architecture, parser or kernels it relies on.',
          fix: `Run vLLM ${rc.minVllmVersion} or newer${rc.nightlyRequired ? ' (the recipe says a nightly build is required)' : ''}.`, source: src });
      } else if (rc.nightlyRequired) {
        add({ rule: 'recipe-nightly', area: 'template', severity: 'info', title: `The vLLM recipe for ${id} says a nightly build is required`, detail: `min_vllm_version ${rc.minVllmVersion ?? '?'} had not shipped when the recipe was written.`, fix: 'Install from the nightly index, or check a newer release.', source: src });
      }
      if ((rc.baseArgs ?? []).includes('--trust-remote-code') && !flags.has('--trust-remote-code')) {
        add({ rule: 'recipe-trust-remote-code', area: 'template', severity: 'warn', title: `The vLLM recipe for ${id} launches with --trust-remote-code; this command does not`,
          detail: 'The model ships Python code in its repo (a config class, tokenizer or architecture). Without the flag vLLM refuses to load it.', fix: 'Add --trust-remote-code (after reading the repo code).', source: src });
      }
      if (rc.toolCallParser && args.toolCallParser && args.toolCallParser !== rc.toolCallParser) {
        add({ rule: 'recipe-tool-parser', area: 'template', severity: 'warn', title: `--tool-call-parser ${args.toolCallParser}, but the vLLM recipe for ${id} uses ${rc.toolCallParser}`,
          detail: 'A parser written for another family does not recognise this model\'s tool-call syntax: tool calls come back as plain text in content, or are cut.', fix: `Use --tool-call-parser ${rc.toolCallParser}.`, source: src });
      } else if (rc.toolCallParser && args.enableAutoToolChoice && !args.toolCallParser) {
        const f = findings.find(x => x.rule === 'tool-parser-missing');
        if (f) { f.fix = `Add --tool-call-parser ${rc.toolCallParser} (the vLLM recipe for ${id}).`; f.source = src; }
      }
      if (rc.reasoningParser && args.reasoningParser && args.reasoningParser !== rc.reasoningParser) {
        add({ rule: 'recipe-reasoning-parser', area: 'template', severity: 'warn', title: `--reasoning-parser ${args.reasoningParser}, but the vLLM recipe for ${id} uses ${rc.reasoningParser}`,
          detail: 'A reasoning parser looks for the family\'s own thinking markers; the wrong one leaves the reasoning inside content or swallows the answer.', fix: `Use --reasoning-parser ${rc.reasoningParser}.`, source: src });
      } else if (rc.reasoningParser && !args.reasoningParser) {
        const f = findings.find(x => x.rule === 'reasoning-parser-missing');
        if (f) { f.fix = `Add --reasoning-parser ${rc.reasoningParser} (the vLLM recipe for ${id}).`; f.source = src; }
        else add({ rule: 'recipe-reasoning-parser', area: 'template', severity: 'info', title: `The vLLM recipe for ${id} passes --reasoning-parser ${rc.reasoningParser}; this command does not`,
          detail: 'Without it the reasoning text comes back inside message.content instead of reasoning_content.', fix: `Add --reasoning-parser ${rc.reasoningParser} if clients read reasoning_content.`, source: src });
      }
      const va = variant ? rc.variants[variant] : null;
      if (va?.extraArgs?.includes('--kv-cache-dtype') && !args.kvCacheDtype && !(ckpt.kvDtype && /fp8/i.test(String(va.extraArgs[va.extraArgs.indexOf('--kv-cache-dtype') + 1])))) {
        const want = va.extraArgs[va.extraArgs.indexOf('--kv-cache-dtype') + 1];
        add({ rule: 'recipe-variant-args', area: 'template', severity: 'info', title: `The vLLM recipe's ${variant} variant passes --kv-cache-dtype ${want}`, detail: `${va.modelId ?? id} is served there with: ${va.extraArgs.join(' ')}.`, fix: `Add --kv-cache-dtype ${want} unless you measured otherwise.`, source: src });
      }
      const rg = card ? RECIPE_GPU_OF[card.id] : undefined;
      if (rg && rc.unsupportedGpus?.includes(rg)) {
        add({ rule: 'recipe-gpu-unsupported', area: 'template', severity: 'warn', title: `The vLLM recipe for ${id} marks ${card!.label} unsupported`, detail: 'The recipe maintainers record a confirmed blocker on this card.', fix: 'Use a card the recipe lists as verified or supported.', source: src });
      }
    }
  }

  // Known issues.
  const effSampler = effectiveSampler(input);
  for (const k of KNOWN_SERVE_ISSUES) {
    if (!k.match.test(modelType) && !k.match.test(input.modelId ?? '') && !k.match.test(model.name ?? '')) continue;
    if (k.when && !k.when({ args, sampler: effSampler.values })) continue;
    checked.push(`known:${k.id}`);
    if (k.engines.includes(engine)) add({ rule: k.id, area: k.id === 'qwen3-greedy' ? 'sampler' : 'template', severity: k.severity, title: k.title, detail: k.detail, fix: k.fix, source: k.source });
    else add({ rule: k.id, area: 'template', severity: 'info', title: `${k.title} (not ${engine === 'vllm' ? 'vLLM' : engine})`, detail: k.detail, fix: 'No change needed on this engine; keep it in mind if the deployment moves.', source: k.source });
  }

  // Sampler defaults vs generation_config.json.
  const gen = input.generationConfig ?? null;
  const samplerDiffs = (rec: SamplerSettings): string[] => {
    const diffs: string[] = [];
    for (const k of SAMPLER_KEYS) {
      const want = rec[k];
      const got = effSampler.values[k];
      if (want == null || got == null) continue;
      const norm = (x: number) => (k === 'top_k' && x < 0 ? 0 : x);
      if (Math.abs(norm(want) - norm(got)) > 1e-9) diffs.push(`${k} ${got} (recommended ${want}, from ${effSampler.origin[k]})`);
    }
    return diffs;
  };
  if (!gen) {
    const card = CARD_SAMPLERS.find(c => c.match.test(input.modelId ?? '') || c.match.test(model.name ?? ''));
    if (card) {
      checked.push('sampler-card');
      const set = args.chatTemplateKwargs?.enable_thinking;
      const thinkingOn = typeof set === 'boolean' ? set : card.thinkingByDefault;
      // Closest row: a launch on any row the card lists is clean, and one on none is told the fewest changes that reach one.
      const diffs = (thinkingOn ? card.thinking : card.nonThinking).map(samplerDiffs).reduce((a, b) => (b.length < a.length ? b : a));
      if (diffs.length) {
        add({ rule: 'sampler-differs-card', area: 'sampler', severity: 'warn', title: `Sampling defaults differ from the model card's ${thinkingOn ? 'thinking' : 'non-thinking'} values: ${diffs.map(d => d.split(' (')[0]).join(', ')}`,
          detail: `${diffs.join('; ')}. The repo ships no generation_config.json, so nothing corrects this at load, and it applies to every request that does not send its own value.`,
          fix: `Pass the card's values in --override-generation-config, or set them in the gateway.`,
          source: card.source });
      }
    } else {
      const set = SAMPLER_KEYS.filter(k => effSampler.origin[k] !== 'engine default' && effSampler.values[k] != null).map(k => `${k} ${effSampler.values[k]}`);
      skipped.push({ check: 'sampler', reason: set.length
        ? `no generation_config.json (fetched for a Hugging Face id), so ${set.join(', ')} from this launch has no recommended value to compare with.`
        : 'no generation_config.json (fetched for a Hugging Face id).' });
    }
  } else {
    checked.push('sampler');
    const rec = readSampler(gen);
    const diffs = samplerDiffs(rec);
    if (diffs.length) {
      add({ rule: 'sampler-differs', area: 'sampler', severity: 'warn', title: `Sampling defaults differ from the model's generation_config.json: ${diffs.map(d => d.split(' (')[0]).join(', ')}`,
        detail: `${diffs.join('; ')}. Applies to every request that does not send its own value. Model makers have traced host-to-host quality gaps to exactly this (Moonshot: "a significant portion" of discrepancies came from decoding-parameter misuse).`,
        fix: lc ? `Pass ${Object.entries(rec).map(([k, v]) => `--${k === 'temperature' ? 'temp' : k === 'repetition_penalty' ? 'repeat-penalty' : k.replace('_', '-')} ${v}`).join(' ')} (llama.cpp does not read generation_config.json).`
          : engine === 'vllm' ? 'Leave --generation-config at auto (the default reads generation_config.json), and do not override it in the gateway.' : 'Let the engine read the model\'s sampling defaults, and do not override them in the gateway.',
        source: 'kimi.com/blog/kimi-vendor-verifier' });
    }
    const eos = gen.eos_token_id ?? config?.eos_token_id;
    const pad = gen.pad_token_id ?? config?.pad_token_id;
    const eosList = Array.isArray(eos) ? eos : eos != null ? [eos] : [];
    if (pad != null && eosList.some(e => e === pad)) {
      add({ rule: 'pad-is-eos', area: 'template', severity: 'info', title: `pad_token_id ${pad} is also an EOS id`,
        detail: 'Serving engines do not pad, so generation is unaffected; a fine-tune on this tokenizer that masks pad tokens out of the loss also masks every EOS, and the tuned model stops learning to stop.',
        fix: 'For fine-tuning, set a distinct pad token.' });
    }
  }

  // ── 6. Change against an older model ───────────────────────────────────────
  let change: ServeChange | null = null;
  if (input.against) {
    checked.push('change');
    change = diffAgainst(input, memory, derived.len, template);
    for (const c of change.changed) {
      add({ rule: 'changed', area: 'change', severity: 'info', title: `${c.key}: ${fmt(c.from)} -> ${fmt(c.to)}`, detail: c.effect, fix: '' });
    }
    for (const n of change.numbers) {
      add({ rule: 'changed-number', area: 'change', severity: 'info', title: `${n.what}: ${n.from} -> ${n.to}`, detail: 'Same engine flags and card, computed for both models.', fix: '' });
    }
  }

  return {
    engine,
    resolved: {
      gpu: card?.id ?? null, gpuMemoryGb: card?.memoryGB ?? null, sm, gpus, tp, pp, dp, expertParallel: ep,
      dtype, quant: lc ? (ggufType ?? 'gguf') : quant, kvCacheDtype: lc ? `${args.cacheTypeK ?? 'f16'}/${args.cacheTypeV ?? 'f16'}` : ((!args.kvCacheDtype || args.kvCacheDtype === 'auto') && engine === 'vllm' && ckpt.kvDtype ? `auto (${ckpt.kvDtype} from the checkpoint)` : (args.kvCacheDtype ?? 'auto')),
      servedLen, servedLenSource, derivedMaxLen: derived.len,
      memFraction: lc ? null : engine === 'vllm' ? (args.gpuMemoryUtilization ?? vllmDefaults?.gpuMemoryUtilization ?? 0.92) : (args.memFractionStatic ?? sglDefault?.memFractionStatic ?? null),
      maxNumSeqs: args.maxNumSeqs ?? null,
      engineVersion: lc ? (input.engineVersion ?? null) : versionLabel,
      engineVersionAssumed: !lc && input.engineVersion == null,
      defaultsAssumed,
    },
    checked, skipped, findings, memory, change, basis: memory?.method === 'upper-bound' ? `${SERVE_BASIS} ${SERVE_BASIS_UPPER_BOUND}` : SERVE_BASIS,
  };
}

const SAMPLER_KEYS = ['temperature', 'top_p', 'top_k', 'repetition_penalty', 'presence_penalty'] as const;

/** What a request gets when it sends nothing: engine default, model file, flags, then the caller's overrides. */
function effectiveSampler(input: ServeInput): { values: SamplerSettings; origin: Record<keyof SamplerSettings, string> } {
  const { engine, args } = input;
  const def = ENGINE_SAMPLER_DEFAULTS[engine];
  const values: SamplerSettings = { temperature: def.temperature, top_p: def.top_p, top_k: def.top_k, repetition_penalty: def.repetition_penalty, presence_penalty: def.presence_penalty };
  const origin = { temperature: 'engine default', top_p: 'engine default', top_k: 'engine default', repetition_penalty: 'engine default', presence_penalty: 'engine default' } as Record<keyof SamplerSettings, string>;
  const readsModel = engine === 'vllm' ? !/^vllm$/i.test(args.generationConfigMode ?? 'auto') : engine === 'sglang' ? !/^openai$/i.test(args.generationConfigMode ?? 'model') : false;
  if (readsModel && input.generationConfig) {
    const m = readSampler(input.generationConfig);
    for (const k of Object.keys(m) as Array<keyof SamplerSettings>) { values[k] = m[k]; origin[k] = 'generation_config.json'; }
  }
  if (engine !== 'vllm' && engine !== 'sglang' && !input.generationConfig) { /* llama.cpp: defaults only */ }
  if (!readsModel && engine !== 'llamacpp') {
    for (const k of Object.keys(origin) as Array<keyof SamplerSettings>) origin[k] = engine === 'vllm' ? 'vLLM default (--generation-config vllm)' : 'SGLang default (--sampling-defaults openai)';
  }
  if (engine === 'llamacpp') for (const k of Object.keys(origin) as Array<keyof SamplerSettings>) origin[k] = 'llama.cpp default';
  for (const [src, s] of [[engine === 'llamacpp' ? 'llama.cpp flag' : '--override-generation-config', args.samplerFlags], ['request / gateway override', input.sampler]] as const) {
    if (!s) continue;
    for (const k of Object.keys(s) as Array<keyof SamplerSettings>) { values[k] = s[k]; origin[k] = src; }
  }
  return { values, origin };
}

const fmt = (v: unknown) => (v === undefined ? '(absent)' : typeof v === 'object' ? JSON.stringify(v) : String(v));

const DIFF_KEYS: Array<[string, string]> = [
  ['model_type', 'A different architecture family: the engine loads a different model class, and every family-specific flag (tool-call parser, reasoning parser, chat template) must be re-chosen.'],
  ['num_hidden_layers', 'Layer count changes weights and KV per token; PP stage splits must be redone.'],
  ['hidden_size', 'Width changes weights, the TP divisibility of every linear, and activation memory.'],
  ['num_attention_heads', 'Head count changes which TP sizes are legal.'],
  ['num_key_value_heads', 'KV heads change KV bytes per token and where TP starts replicating KV.'],
  ['head_dim', 'Head dimension changes KV bytes per token and the attention kernels that apply.'],
  ['intermediate_size', 'FFN width changes weights and which TP sizes divide it.'],
  ['moe_intermediate_size', 'Expert width changes which TP sizes divide it (and block-quant alignment).'],
  ['num_experts', 'Expert count changes legal EP sizes and expert weight memory.'],
  ['num_local_experts', 'Expert count changes legal EP sizes and expert weight memory.'],
  ['vocab_size', 'Vocabulary changes the embedding and LM head; the tokenizer changes with it, so token budgets and stop ids measured on the old model no longer apply.'],
  ['max_position_embeddings', 'The longest servable length changes; --max-model-len / --context-length may now be past it or leave length unused.'],
  ['rope_scaling', 'Rope scaling changes the derived maximum length and short-context quality.'],
  ['rope_theta', 'Rope base changes how positions are encoded; any rope override written for the old model is wrong for this one.'],
  ['sliding_window', 'Sliding window changes KV per token at long lengths and which attention backends apply.'],
  ['torch_dtype', 'Stored dtype changes weight memory and which cards run it natively.'],
  ['quantization_config', 'Quantization changes weight memory, which cards run it, and --quantization must match it.'],
  ['tie_word_embeddings', 'Tied embeddings change weight memory by one vocab x hidden matrix.'],
  ['bos_token_id', 'BOS id changes: prompt templates and BOS handling must follow.'],
  ['eos_token_id', 'Stop ids change: a gateway or client that hard-codes stop token ids stops at the wrong place or never stops.'],
  ['pad_token_id', 'Pad id changes (matters for batched fine-tuning, not for serving engines).'],
];

function diffAgainst(input: ServeInput, mem: ServeMemory | null, derivedLen: number | null, template: string | null): ServeChange {
  const old = input.against!;
  const a = (old.config ?? {}) as Record<string, unknown>;
  const b = (input.config ?? {}) as Record<string, unknown>;
  const changed: ServeChange['changed'] = [];
  const same = (x: unknown, y: unknown) => JSON.stringify(x ?? null) === JSON.stringify(y ?? null);
  for (const [k, effect] of DIFF_KEYS) {
    const ka = k === 'torch_dtype' ? (a.torch_dtype ?? a.dtype) : a[k];
    const kb = k === 'torch_dtype' ? (b.torch_dtype ?? b.dtype) : b[k];
    if (ka === undefined && kb === undefined) continue;
    if (!same(ka, kb)) changed.push({ key: k, from: ka, to: kb, effect });
  }
  const tOld = chatTemplateOf(old);
  if ((tOld ?? '') !== (template ?? '')) {
    changed.push({ key: 'chat_template', from: tOld ? `hash ${templateHash(tOld)}` : undefined, to: template ? `hash ${templateHash(template)}` : undefined,
      effect: input.args.chatTemplate ? 'The model\'s own template changed, but --chat-template overrides both: the override was written for one of them at most.' : 'Every chat request renders differently: re-render a reference conversation (with tool calls) and re-run the evals that depend on format.' });
  }
  const ga = readSampler(old.generationConfig ?? {});
  const gb = readSampler(input.generationConfig ?? {});
  for (const k of ['temperature', 'top_p', 'top_k', 'repetition_penalty'] as const) {
    if (ga[k] != null || gb[k] != null) if (ga[k] !== gb[k]) changed.push({ key: `generation_config.${k}`, from: ga[k], to: gb[k], effect: 'The recommended sampling changes; a gateway that pins the old value now overrides the new model\'s recommendation.' });
  }
  const numbers: ServeChange['numbers'] = [];
  const oldReport = checkServeConfig({
    engine: input.engine, args: input.args, gpu: input.gpu, gpus: input.gpus, sampler: input.sampler,
    model: old.model, config: old.config ?? null, tokenizerConfig: old.tokenizerConfig ?? null,
    chatTemplateFile: old.chatTemplateFile ?? null, generationConfig: old.generationConfig ?? null, modelId: old.modelId,
  });
  const om = oldReport.memory;
  if (om && mem) {
    numbers.push({ what: 'weights per GPU', from: gbs(om.weightsGbPerGpu), to: gbs(mem.weightsGbPerGpu) });
    numbers.push({ what: 'KV bytes per token per GPU', from: Math.round(om.kvBytesPerTokenPerGpu).toLocaleString('en-US'), to: Math.round(mem.kvBytesPerTokenPerGpu).toLocaleString('en-US') });
    numbers.push({ what: 'concurrent full-length sequences (upper bound)', from: String(Math.floor(om.maxConcurrentFullLength)), to: String(Math.floor(mem.maxConcurrentFullLength)) });
  }
  if (oldReport.resolved.derivedMaxLen !== derivedLen) {
    numbers.push({ what: 'derived maximum length', from: String(oldReport.resolved.derivedMaxLen ?? 'n/a'), to: String(derivedLen ?? 'n/a') });
  }
  return { against: old.modelId ?? old.model.name ?? 'previous model', changed, numbers };
}

// ── Text rendering ───────────────────────────────────────────────────────────

const ENGINE_NAME: Record<ServeEngine, string> = { vllm: 'vLLM', sglang: 'SGLang', llamacpp: 'llama.cpp' };

export function renderServeText(r: ServeReport, name = 'model'): string {
  const L: string[] = [];
  const R = r.resolved;
  L.push('');
  L.push(`  ${name} on ${ENGINE_NAME[r.engine]}`);
  const par = r.engine === 'llamacpp' ? '' : `TP ${R.tp} x PP ${R.pp} x DP ${R.dp}${R.expertParallel ? ' + EP' : ''}, `;
  L.push(`  ${par}${R.gpus} x ${R.gpu ?? '(no card given)'}${R.sm ? ` (sm${R.sm})` : ''}${r.engine === 'llamacpp' ? '' : `, dtype ${R.dtype}`}, weights ${R.quant ?? 'unquantized'}, KV cache ${R.kvCacheDtype}`);
  L.push(`  served length ${R.servedLen ?? 'n/a'} (${R.servedLenSource}); the model's derived maximum ${R.derivedMaxLen ?? 'n/a'}`);
  if (R.engineVersion) L.push(`  engine ${R.engineVersion}${R.engineVersionAssumed ? ' (assumed; pass --' + r.engine + '-version to change)' : ''}`);
  for (const d of R.defaultsAssumed.filter(x => !/^(vLLM|SGLang) /.test(x))) L.push(`  default assumed: ${d}`);
  for (const e of r.environment ?? []) if (e.effect !== 'not-modelled') L.push(`  environment: ${e.what}`);
  if (r.memory) {
    const m = r.memory;
    L.push('');
    const g = (x: number) => `${x.toFixed(2)} GiB`;
    const gb2gib = (x: number) => (x * 1e9) / 1024 ** 3;
    if (m.method === 'engine' && r.engine === 'vllm' && m.reserve && m.pool) {
      L.push(`  memory per GPU, predicted: ${g(m.cardTotalGib!)} x ${R.memFraction} = ${g(gb2gib(m.budgetGbPerGpu))}`);
      for (const t of m.reserve) L.push(`                   - ${t.what} ${g(t.gib)}${t.measuredByEngine ? ' (estimate; vLLM measures this)' : ''}`);
      L.push(`                   = KV cache ${g(gb2gib(m.kvCapacityGbPerGpu))}: ${m.pool.numBlocks.toLocaleString('en-US')} blocks of ${m.pool.blockSize} tokens (${m.pool.groups.map(x => `${x.layers} ${x.kind}`).join(', ')})`);
      L.push(`                   ${Math.round(m.kvBytesPerTokenPerGpu).toLocaleString('en-US')} KV bytes per token over the full-length layers; one full-length request ${g(gb2gib(m.kvGbPerSequencePerGpu))}`);
      L.push(`                   vLLM would print: GPU KV cache size: ${m.tokenCapacity.toLocaleString('en-US')} tokens; Maximum concurrency for ${(R.servedLen ?? 0).toLocaleString('en-US')} tokens per request: ${m.maxConcurrentFullLength.toFixed(2)}x`);
    } else if (m.method === 'engine' && r.engine === 'sglang') {
      L.push(`  memory per GPU, predicted: ${g(m.cardTotalGib!)} x mem_fraction_static ${R.memFraction}${m.sglangDefault && m.sglangDefault.memFractionStatic !== R.memFraction ? ` (SGLang's own default here: ${m.sglangDefault.memFractionStatic})` : ' (SGLang\'s own default)'} = ${g(gb2gib(m.budgetGbPerGpu))}`);
      L.push(`                   - weights ${g(gb2gib(m.weightsGbPerGpu))}`);
      L.push(`                   = KV cache ${g(gb2gib(m.kvCapacityGbPerGpu))}: ~${m.tokenCapacity.toLocaleString('en-US')} tokens at ${Math.round(m.kvBytesPerTokenPerGpu).toLocaleString('en-US')} bytes per token, ${Math.floor(m.maxConcurrentFullLength)} full-length requests`);
    } else if (r.engine === 'llamacpp') {
      L.push(`  memory per GPU, predicted: card ${m.budgetGbPerGpu.toFixed(1)} GB, weights ${m.weightsGbPerGpu.toFixed(2)} GB, KV for ${m.tokenCapacity.toLocaleString('en-US')} tokens ${m.kvCapacityGbPerGpu.toFixed(2)} GB (allocated up front), total ${(m.weightsGbPerGpu + m.kvCapacityGbPerGpu).toFixed(2)} GB`);
      L.push(`                   ${Math.round(m.kvBytesPerTokenPerGpu).toLocaleString('en-US')} KV bytes per token; one full-length sequence ${m.kvGbPerSequencePerGpu.toFixed(2)} GB`);
    } else {
      L.push(`  memory per GPU, upper bound   budget ${m.budgetGbPerGpu.toFixed(1)} GB, weights ${m.weightsGbPerGpu.toFixed(2)} GB, KV room ${m.kvCapacityGbPerGpu.toFixed(2)} GB`);
      L.push(`                   ${Math.round(m.kvBytesPerTokenPerGpu).toLocaleString('en-US')} KV bytes per token; one full-length sequence ${m.kvGbPerSequencePerGpu.toFixed(2)} GB`);
      L.push(`                   at most ${Math.floor(m.maxConcurrentFullLength)} concurrent full-length sequences (${m.tokenCapacity.toLocaleString('en-US')} tokens)`);
    }
    L.push(`                   weights: ${m.weightsBasis}`);
    if (m.cardTotalSource && m.method === 'engine' && r.engine !== 'llamacpp') L.push(`                   card total: ${m.cardTotalSource}`);
    for (const n of m.layoutNotes ?? []) L.push(`                   ${n}`);
  }
  const order = { block: 0, warn: 1, info: 2 } as const;
  const fs = [...r.findings].sort((a, b) => order[a.severity] - order[b.severity]);
  L.push('');
  if (!fs.length) L.push('  no findings in the checks that ran');
  for (const f of fs) {
    const tag = f.severity === 'block' ? 'block' : f.severity === 'warn' ? 'warn ' : 'info ';
    L.push(`  ${tag} ${f.title}`);
    if (f.detail) L.push(`        ${f.detail}`);
    if (f.fix) L.push(`        fix: ${f.fix}`);
    if (f.source) L.push(`        source: ${f.source}`);
  }
  L.push('');
  L.push(`  checked: ${r.checked.join(', ') || 'nothing'}`);
  for (const s of r.skipped) L.push(`  not checked: ${s.check}: ${s.reason}`);
  L.push('');
  L.push(`  ${r.basis}`);
  L.push('');
  return L.join('\n');
}
