/**
 * The Hub files a serving launch reads, fetched the same way in the CLI and in
 * the browser.
 *
 * `scripts/hfInspect.ts::fetchServeSide` (the CLI's `serve-check`) and the
 * app's pre-check sheet both need config.json, tokenizer_config.json,
 * chat_template.jinja, generation_config.json, the safetensors index and the
 * Hub API record, and both build the same graph from the config. One fetcher
 * and one graph builder, so `npx neurarch serve-check` and the sheet cannot
 * read a checkpoint two ways.
 *
 * Browser-safe: no node imports. Auth is the caller's (the CLI passes
 * HF_TOKEN, the app passes nothing for a public repo).
 */
import { convertHFConfigToModel, normalizeAndAugmentConfig } from './hfModelLoader';
import type { ModelArchitecture } from '@/types';
import { withHfQuantConfig, type PublishedWeights } from './serveConfigCheck';

export const HUB_API = 'https://huggingface.co/api/models';

/** The raw files, each null when the repo does not ship it or it could not be read. */
export interface HubServeFiles {
  config: Record<string, unknown> | null;
  tokenizerConfig: Record<string, unknown> | null;
  chatTemplateFile: string | null;
  generationConfig: Record<string, unknown> | null;
  index: unknown;
  api: unknown;
}

/**
 * Fetch the files at `revision` (default main). A missing optional file is
 * null, never an error: plenty of base models have no template.
 */
export async function fetchHubServeFiles(
  ref: string,
  opts: { fetchImpl?: typeof fetch; headers?: Record<string, string>; revision?: string } = {},
): Promise<HubServeFiles> {
  const fetchImpl = opts.fetchImpl ?? fetch;
  const headers = opts.headers ?? {};
  const rev = encodeURIComponent(opts.revision ?? 'main');
  const get = async (file: string, json: boolean): Promise<unknown> => {
    try {
      const res = await fetchImpl(`https://huggingface.co/${ref}/resolve/${rev}/${file}`, { headers });
      if (!res.ok) return null;
      return json ? await res.json() : await res.text();
    } catch { return null; }
  };
  const [config, tok, tmpl, gen, index, api, hfQuant] = await Promise.all([
    get('config.json', true), get('tokenizer_config.json', true), get('chat_template.jinja', false), get('generation_config.json', true),
    get('model.safetensors.index.json', true),
    (async () => { try { const r = await fetchImpl(opts.revision ? `${HUB_API}/${ref}/revision/${rev}` : `${HUB_API}/${ref}`, { headers }); return r.ok ? await r.json() : null; } catch { return null; } })(),
    // NVIDIA ModelOpt (<= 0.29) keeps the quantization here, not in config.json.
    get('hf_quant_config.json', true),
  ]);
  const obj = (v: unknown) => (v && typeof v === 'object' ? v as Record<string, unknown> : null);
  const cfg = obj(config);
  return {
    config: cfg ? withHfQuantConfig(cfg, hfQuant) : null,
    tokenizerConfig: obj(tok),
    chatTemplateFile: typeof tmpl === 'string' && tmpl.trim() ? tmpl : null,
    generationConfig: obj(gen),
    index,
    api,
  };
}

/** The graph every sizing call reads: the `/m/` path's normalisation, then the converter. */
export function graphFromHubConfig(modelId: string, key: string, name: string, config: Record<string, unknown>): ModelArchitecture {
  return {
    id: key, name,
    ...convertHFConfigToModel(
      modelId,
      normalizeAndAugmentConfig({ ...config, _configSource: 'config' } as never, modelId),
    ),
    createdAt: '', updatedAt: '',
  } as ModelArchitecture;
}

const STORED_BYTES: Record<string, number> = { F64: 8, F32: 4, F16: 2, BF16: 2, F8_E4M3: 1, F8_E5M2: 1, F8_E8M0: 1 };

/**
 * The checkpoint's stored size: the safetensors index's metadata.total_size
 * (bytes, exact), or for a single-file repo the Hub API's per-dtype counts when
 * every dtype is one whose element size is known. Packed integer dtypes (U8,
 * I8, I32 holding 4-bit values) are counted by the API in a unit that is not
 * bytes, so they give no size without the index.
 */
export function publishedWeightsOf(ref: string, index: unknown, api: unknown): PublishedWeights | null {
  const meta = (index && typeof index === 'object' ? (index as Record<string, unknown>).metadata : null) as Record<string, unknown> | null;
  const st = (api && typeof api === 'object' ? (api as Record<string, unknown>).safetensors : null) as Record<string, unknown> | null;
  const params = st?.parameters && typeof st.parameters === 'object' ? st.parameters as Record<string, number> : null;
  const total = Number(meta?.total_size);
  if (Number.isFinite(total) && total > 0) {
    return { totalBytes: total, source: `huggingface.co/${ref} model.safetensors.index.json metadata.total_size`, dtypeParams: params, saveFormat: meta?.save_format != null ? String(meta.save_format) : null };
  }
  if (params && Object.keys(params).length && Object.keys(params).every(k => k in STORED_BYTES)) {
    const bytes = Object.entries(params).reduce((a, [k, v]) => a + Number(v) * STORED_BYTES[k], 0);
    if (bytes > 0) return { totalBytes: bytes, source: `${HUB_API}/${ref} safetensors.parameters x dtype size`, dtypeParams: params, saveFormat: null };
  }
  return null;
}
