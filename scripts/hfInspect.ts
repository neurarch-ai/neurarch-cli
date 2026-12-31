/**
 * hfInspect — turn a Hugging Face model id into the two numbers that decide
 * whether anything else we say is worth reading: the parameter count derived
 * from `config.json` alone, and the one the published checkpoint actually
 * stores.
 *
 * This is the engine behind `npx neurarch <model-id>`. It is the same path
 * `/m/` publishes (`scripts/model-pages.ts::factsFor`), pointed at one model
 * fetched live instead of at a committed snapshot, so the CLI cannot report a
 * different number from the page for the same checkpoint. Everything it needs
 * from the network is public and unauthenticated; `HF_TOKEN` in the
 * environment is only for gated repos, and `hfModelLoader` reads it itself.
 *
 * It lives in `scripts/` and not `lib/` because `lib/` is the Vercel functions'
 * typecheck root (`tsconfig.api.json`, no DOM lib), and this reaches through
 * `model-pages.ts` into the app.
 *
 * Build: `npm run build:hf-cli` -> packages/neurarch-cli/engine.bundle.mjs.
 * It is part of `npm run build:actions`, so the pre-push freshness gate fails
 * if the bundle and this file disagree.
 */
import { fetchHFModelConfig } from '../src/utils/hfModelLoader';
import { factsFor, keyFor, type Snapshot, type ModelFacts, AGREE_TOLERANCE } from './model-pages';
import { buildPlan, withSeqLen, DEFAULT_SEQ_LEN, type AttentionImpl } from '../src/utils/modelPlan';
import { inferencePeakFor, type InferencePeak, type InferencePrecision } from '../src/utils/inferenceMemory';
import type { ModelArchitecture } from '../src/types';
import { readStoredHead } from './storedHead';
import { inputContractOf, checkDataFit, type DataSpec, type DataFitReport } from '../src/utils/configDataFit';
import { checkParallelLayout, type ParallelLayout as Layout, type LayoutReport as LReport } from '../src/utils/parallelLayout';
import { defaultLoader, isGraphPath } from './rightsize';
import { checkServeConfig, checkpointQuant, type ServeModelSide, type ServeReport, type ServeArgs, type ServeEngine, type SamplerSettings, type GgufSummary } from '../src/utils/serveConfigCheck';
import { ggufFromLaunch } from './ggufHeader';
import { fetchHubServeFiles, graphFromHubConfig, publishedWeightsOf } from '../src/utils/hubServeFiles';
export type { DataSpec, DataFitReport };

export { AGREE_TOLERANCE, keyFor };
export { storedTwiceSentence } from './model-pages';
export type { ModelFacts };
export { parseHumanSize, renderLoraText, readAttention, attentionPhrase, readSeqLen, DEFAULT_SEQ_LEN } from '../src/utils/modelPlan';
export { PREFLIGHT_GPUS } from '../src/utils/preflightReport';
export { readInferencePrecision, INFERENCE_PRECISIONS, DEFAULT_GEN_TOKENS, DEFAULT_INFERENCE_BATCH, DEFAULT_INFERENCE_PRECISION } from '../src/utils/inferenceMemory';
export type { InferencePeak };
export { CHANGE_HEADROOM } from '../src/utils/changeSpec';

/** What the Hub says about the checkpoint, independent of how we read it. */
export interface HubInfo {
  modelId: string;
  name: string;
  modelType: string;
  pipelineTag: string | null;
  downloads: number;
  /** `safetensors.total`: scalars actually stored in the weight files. Null
   *  when the repo publishes no safetensors index, which is the one case where
   *  there is nothing to check our count against. */
  publishedParams: number | null;
  publishedSource: string;
}

export type InspectResult =
  | { ok: true; hub: HubInfo; facts: ModelFacts }
  /** Every refusal names what was missing rather than printing a number we
   *  cannot stand behind. `reason` is the sentence the CLI shows. */
  | { ok: false; hub: HubInfo | null; reason: string; sizing?: SizingFacts };

/**
 * What sizing needs from a read: the config and the names, nothing else.
 * Present on a refusal whose only reason is the missing safetensors index, so
 * `--batch` / `--inference` can still size the job while the plain comparison
 * keeps refusing. A peak is arithmetic over the config; the comparison needs a
 * published count, and only the comparison is missing.
 */
export interface SizingFacts {
  key: string;
  snap: Pick<Snapshot, 'modelId' | 'name' | 'config'>;
}

const HUB = 'https://huggingface.co/api/models';

async function hubInfo(modelId: string, fetchImpl: typeof fetch): Promise<HubInfo | null> {
  const headers: Record<string, string> = {};
  const token = typeof process !== 'undefined' ? process.env?.HF_TOKEN?.trim() : undefined;
  if (token) headers.Authorization = `Bearer ${token}`;
  let res: Response;
  try {
    res = await fetchImpl(`${HUB}/${modelId}`, { headers });
  } catch {
    return null;
  }
  if (!res.ok) return null;
  const info = (await res.json()) as Record<string, any>;
  const total = info?.safetensors?.total;
  return {
    modelId,
    name: modelId.split('/').pop() ?? modelId,
    modelType: String(info?.config?.model_type ?? 'unknown'),
    pipelineTag: info?.pipeline_tag ?? null,
    downloads: Number(info?.downloads ?? 0),
    publishedParams: typeof total === 'number' && total > 0 ? total : null,
    publishedSource: `${HUB}/${modelId}`,
  };
}

/**
 * What one training run of this checkpoint would cost, on a workload the
 * caller states.
 *
 * The whole reason this is a separate call and not a field on the read: a
 * price without a workload is a price for 50,000 assumed rows, and nobody
 * trains anything on 50,000 rows. `samples` is the number the user typed
 * (`--data 3M`), so the sentence under the figure can quote it back and be
 * disagreed with.
 *
 * Everything here is arithmetic over the reconstructed graph. Nothing was
 * trained, nothing was measured, and the honest verb is "quoted".
 *
 * A token model is sized at `seqLen` tokens, or by default at
 * `DEFAULT_SEQ_LEN` (the config's own context when shorter), never at
 * `max_position_embeddings`: that is the longest input the model accepts, and
 * sizing Qwen3-0.6B's training peak at its 40,960 put ~191 GB on a model people
 * fine-tune on one card. Same option `/api/v1/plan` and `rightsize` read.
 */
export function priceHFModel(
  facts: SizingFacts,
  workload: { samples: number; source: string } | undefined,
  run?: { gpu?: string; epochs?: number; batchSize?: number },
  spec?: unknown,
  attention?: AttentionImpl,
  seqLen?: number,
): { plan: ReturnType<typeof buildPlan> } {
  const model = graphOfFacts(facts);
  return { plan: buildPlan(model, { workload, run, ...(spec != null ? { spec } : {}), ...(attention ? { attention } : {}), seqLen: seqLen ?? 'default' }) };
}

/** The graph every sizing call reads: the `/m/` path's normalisation, then the converter. */
export function graphOfFacts(facts: SizingFacts): ModelArchitecture {
  return graphFromHubConfig(facts.snap.modelId, facts.key, facts.snap.name, facts.snap.config as Record<string, unknown>);
}

/**
 * Whether the data the caller describes fits what this checkpoint's config
 * accepts: sequence length against the position scheme, tokenizer size against
 * the embedding, labels against a classification head, image size and
 * channels against the first layer. The label count comes from the config
 * (the reconstructed graph carries no head), the rest from the same graph
 * `priceHFModel` sizes.
 */
export function dataFitHFModel(facts: SizingFacts, data: DataSpec): DataFitReport {
  return checkDataFit(inputContractOf(graphOfFacts(facts), facts.snap.config), data);
}

/**
 * The inference peak of this checkpoint: weights at `precision` plus the KV
 * cache at prompt + generated tokens. Same graph `priceHFModel` sizes.
 */
export function inferHFModel(
  facts: SizingFacts,
  opts: { batch?: number; promptTokens?: number; genTokens?: number; precision?: InferencePrecision },
): InferencePeak | null {
  const model = graphOfFacts(facts);
  const prompt = opts.promptTokens ?? withSeqLen(model, null).seqLen ?? DEFAULT_SEQ_LEN;
  // Without --precision, the weights are sized at what the checkpoint stores
  // (MXFP4, FP8, AWQ...), not at bf16: the 2026-10-22 audit found gpt-oss-120b
  // quoted at 233.6 GB here while serve-check, reading the same config, said
  // one H100 holds it.
  const precision = opts.precision ?? checkpointPrecision(facts.snap.config as Record<string, unknown>);
  return inferencePeakFor(model, { batch: opts.batch, promptTokens: prompt, genTokens: opts.genTokens, precision });
}

/** The inference precision a checkpoint's stored quantization implies, or undefined for an unquantized one. */
export function checkpointPrecision(config: Record<string, unknown> | null | undefined): InferencePrecision | undefined {
  const q = checkpointQuant(config ?? null);
  // MXFP4, NVFP4 and FP8 name a method and leave `bits` empty; AWQ and GPTQ give bits.
  const m = (q.store ?? q.method ?? '').toLowerCase();
  const bits = q.bits ?? (/fp4|mxfp4|nvfp4|awq|gptq|w4/.test(m) ? 4 : /fp8|int8|w8|mxfp8/.test(m) ? 8 : null);
  if (bits == null) return undefined;
  return bits <= 4 ? 'int4' : bits <= 8 ? 'int8' : undefined;
}

/**
 * The change spec the CLI flags describe, or null when none was given. Kept
 * beside `priceHFModel` so the flags and the spec they become are read by one
 * function and the same one the tests call.
 *
 *   --lora r=16,targets=q_proj,v_proj   --quant int8   --fit a100-40g
 *   --serve gpu=a100-40g,ctx=4096,gen=256,batch=8
 */
export function specFromFlags(flags: { lora?: string; quant?: string; fit?: string; serve?: string }): Record<string, unknown> | null {
  const spec: Record<string, unknown> = {};
  // "r=16,targets=q_proj,v_proj": a comma inside a value is the value's own
  // list, so a part with no "=" continues the previous key rather than
  // starting a new one.
  const kv = (s: string): Record<string, string> => {
    const out: Record<string, string> = {};
    let last: string | null = null;
    for (const part of s.split(',')) {
      const i = part.indexOf('=');
      if (i > 0) { last = part.slice(0, i).trim(); out[last] = part.slice(i + 1).trim(); }
      else if (part.trim() && last) out[last] = `${out[last]},${part.trim()}`;
      else if (part.trim()) out[part.trim()] = '';
    }
    return out;
  };
  if (flags.lora != null) {
    const o = kv(flags.lora);
    const targets = (o.targets ?? o.target ?? '').split(/[,;+ ]/).map(s => s.trim()).filter(Boolean);
    spec.adapter = { peft: o.peft ?? (o.qlora != null ? 'qlora' : 'lora'), rank: o.r ?? o.rank ?? 16, targets };
  }
  if (flags.quant != null) spec.quant = flags.quant;
  if (flags.fit != null) spec.constraints = { must_fit: flags.fit };
  if (flags.serve != null) {
    const o = kv(flags.serve);
    spec.serving = { gpu: o.gpu ?? flags.fit ?? 'a100-40g', promptTokens: o.ctx ?? o.prompt ?? 1024, genTokens: o.gen ?? 256, batchSize: o.batch ?? 8 };
  }
  return Object.keys(spec).length ? spec : null;
}

/**
 * Read one model. `fetchImpl` is injectable so the tests never touch the Hub.
 */
export async function inspectHFModel(
  modelId: string,
  fetchImpl: typeof fetch = fetch,
): Promise<InspectResult> {
  const hub = await hubInfo(modelId, fetchImpl);
  if (!hub) {
    return {
      ok: false,
      hub: null,
      reason: `Hugging Face has no readable record of "${modelId}". Check the id, or set HF_TOKEN if the repo is gated.`,
    };
  }
  const config = await fetchHFModelConfig(modelId);
  if (!config) {
    return { ok: false, hub, reason: `${modelId} publishes no config.json we can read, so there is no architecture to derive.` };
  }
  if (hub.publishedParams == null) {
    return {
      ok: false,
      hub,
      reason: `${modelId} publishes no safetensors index, so there is nothing to check a derived count against. A number without that comparison is a claim, not a measurement.`,
      // Sizing does not need the published count; only the comparison does.
      sizing: { key: keyFor(modelId), snap: { modelId, name: hub.name, config: config as unknown as Record<string, unknown> } },
    };
  }
  const snap: Snapshot = {
    modelId,
    name: hub.name,
    modelType: hub.modelType,
    pipelineTag: hub.pipelineTag,
    downloads: hub.downloads,
    familyDownloads: hub.downloads,
    publishedParams: hub.publishedParams,
    publishedSource: hub.publishedSource,
    fetchedAt: new Date().toISOString(),
    config: config as unknown as Record<string, unknown>,
  };
  // The same header read `/m/` commits, done live: whether the file stores a
  // tied matrix twice is a fact about the file, so it is read from the file.
  // An unreadable header leaves it unread (null), never assumed once.
  const stored = await readStoredHead(modelId, fetchImpl);
  snap.storedTensors = 'error' in stored ? null : { tensors: stored.tensors, source: stored.source, fetchedAt: stored.fetchedAt };
  const facts = factsFor(keyFor(modelId), snap);
  if ('skipped' in facts) return { ok: false, hub, reason: facts.skipped };
  return { ok: true, hub, facts };
}

// `npx neurarch rightsize <jobs.csv>`: requested vs needed over past jobs.
export { rightsize, renderMarkdown, headline, applyPrices, DEFAULT_CARDS, PRICE_SOURCE } from './rightsize';
export { oomReport, renderOomText } from './oomReport';

// `npx neurarch layout <model> --tp 4 --pp 4 ...`: is this parallel split legal,
// balanced, and worth running. The check is `src/utils/parallelLayout.ts`; this
// only resolves the model reference to the same graph every other sizing call
// reads (the `/m/` normalisation for an HF id, the file for a graph path).
export { readLayout, readHistogram, renderLayoutText, resolveLayoutGpu, LAYOUT_BASIS } from '../src/utils/parallelLayout';
export type { ParallelLayout, LayoutReport } from '../src/utils/parallelLayout';

export async function layoutHFModel(ref: string, layout: Layout): Promise<{ name: string; report: LReport } | { error: string }> {
  let model: ModelArchitecture;
  if (isGraphPath(ref)) {
    const r = await defaultLoader(ref);
    if ('error' in r) return { error: r.error };
    model = r.model;
  } else {
    const config = await fetchHFModelConfig(ref);
    if (!config) return { error: `Hugging Face has no readable config.json for "${ref}" (check the id, or set HF_TOKEN for a gated repo)` };
    model = graphOfFacts({ key: keyFor(ref), snap: { modelId: ref, name: ref, config: config as unknown as Record<string, unknown> } });
  }
  return { name: model.name || ref, report: checkParallelLayout(model, layout) };
}

// `npx neurarch serve-check <model> --engine vllm --gpu h100 --gpus 4 -- <launch command>`:
// will this vLLM / SGLang / llama.cpp launch start, does it hold what it was
// asked to, and does it serve the model the way it was published. The check is
// `src/utils/serveConfigCheck.ts`; this only fetches the files it reads.
export { readReceiptInput, readStartupPlan, readStartupLog, buildReceipt, renderReceiptText, predictionFromReport } from '../src/utils/vllmReceipt';
export { resolveServeGpu, SERVE_EXTRA_CARDS } from '../src/utils/serveConfigCheck';
export { parseServeCommand, tokenizeCommand, detectEngine, readSampler, renderServeText, checkServeConfig, SERVE_BASIS, QUANT_SUPPORT, GGUF_BPW, SERVE_ENGINES } from '../src/utils/serveConfigCheck';
export type { ServeReport, ServeArgs, ServeEngine, SamplerSettings, GgufSummary } from '../src/utils/serveConfigCheck';
export { parseGgufHeader, summarizeGguf, GGML_TYPES } from './ggufHeader';

/**
 * The four files a serving launch reads from a Hub repo: config.json, and,
 * when they exist, tokenizer_config.json, chat_template.jinja (newer repos ship
 * the template as its own file) and generation_config.json. A missing optional
 * file is null, never an error: plenty of base models have no template.
 */
export async function fetchServeSide(
  ref: string,
  fetchImpl: typeof fetch = fetch,
  revision?: string,
): Promise<ServeModelSide | { error: string }> {
  if (isGraphPath(ref)) {
    const r = await defaultLoader(ref);
    if ('error' in r) return { error: r.error };
    return { model: r.model, config: null, modelId: ref };
  }
  const headers: Record<string, string> = {};
  const token = typeof process !== 'undefined' ? process.env?.HF_TOKEN?.trim() : undefined;
  if (token) headers.Authorization = `Bearer ${token}`;
  // The files at the commit the launch serves (`--revision`), not at main: the verdict is about what loads.
  const f = await fetchHubServeFiles(ref, { fetchImpl, headers, ...(revision ? { revision } : {}) });
  if (!f.config) return { error: revision ? `Hugging Face has no readable config.json for "${ref}" at revision ${revision} (check the commit exists, or set HF_TOKEN for a gated repo)` : `Hugging Face has no readable config.json for "${ref}" (check the id, or set HF_TOKEN for a gated repo)` };
  const model = graphOfFacts({ key: keyFor(ref), snap: { modelId: ref, name: ref, config: f.config } });
  return {
    model, config: f.config, modelId: ref,
    tokenizerConfig: f.tokenizerConfig,
    chatTemplateFile: f.chatTemplateFile,
    generationConfig: f.generationConfig,
    publishedWeights: publishedWeightsOf(ref, f.index, f.api),
  };
}

export { publishedWeightsOf };

export async function serveCheckHFModel(
  ref: string,
  opts: { engine: ServeEngine; args: ServeArgs; gpu?: string; gpus?: number; sampler?: SamplerSettings; against?: string; engineVersion?: string; readGguf?: boolean; gpuMemGiB?: number; gpuMemUsedGiB?: number },
  fetchImpl: typeof fetch = fetch,
): Promise<{ name: string; report: ServeReport; ggufError?: string } | { error: string }> {
  // The launch's --revision belongs to the model it serves; a different id given before the flags is read at main.
  const revision = !opts.args.model || opts.args.model === ref ? opts.args.revisionPins?.revision : undefined;
  const side = await fetchServeSide(ref, fetchImpl, revision);
  if ('error' in side) return side;
  // llama.cpp: read the GGUF header the launch names (local -m file, or -hf repo:quant on the Hub).
  let gguf: GgufSummary | null = null;
  let ggufError: string | undefined;
  if (opts.engine === 'llamacpp' && opts.readGguf !== false) {
    const token = typeof process !== 'undefined' ? process.env?.HF_TOKEN?.trim() : undefined;
    const g = await ggufFromLaunch({ model: opts.args.model, ggufFile: opts.args.ggufFile }, fetchImpl, token);
    if (g && 'error' in g) ggufError = g.error; else gguf = g;
  }
  let against: ServeModelSide | undefined;
  if (opts.against) {
    const a = await fetchServeSide(opts.against, fetchImpl);
    if ('error' in a) return { error: `--against ${opts.against}: ${a.error}` };
    against = a;
  }
  const report = checkServeConfig({ ...side, engine: opts.engine, args: opts.args, gpu: opts.gpu, gpus: opts.gpus, sampler: opts.sampler, against, engineVersion: opts.engineVersion, gguf, gpuMemGiB: opts.gpuMemGiB, gpuMemUsedGiB: opts.gpuMemUsedGiB });
  if (ggufError) report.skipped.push({ check: 'gguf-header', reason: `${ggufError}; the quant type was read from the file name instead.` });
  return { name: ref, report, ...(ggufError ? { ggufError } : {}) };
}
