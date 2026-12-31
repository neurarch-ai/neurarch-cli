/**
 * Hugging Face Model Loader
 * Fetches model configurations from Hugging Face Hub and converts them to our component representation
 */

import { ModelArchitecture, MLComponent, ComponentConnection, ModelFileFacts } from '@/types';
import { rebuildNodeIO } from './graphIO';
import { useProviderStore } from '@/utils/providerStore';
import { fetchHubSafetensorsHeaders, type HubHeaders } from './safetensorsHub';
import { buildTensorInventory, inventoryFacts } from './tensorInventory';

/**
 * Optional Authorization header for HF Hub requests. A user-supplied (BYOK)
 * HuggingFace token lets us read the REAL config.json of gated / private repos
 * (real Llama, Gemma-3, …) instead of silently falling back to a generic family
 * template. The token lives only in the browser (localStorage via providerStore)
 * and is sent solely to huggingface.co. Returns `{}` when no token is set.
 */
function hfAuthHeaders(): Record<string, string> {
  // Under Node (the neurarch-mcp server bundles this file) there is no
  // provider store; HF_TOKEN in the environment is the equivalent. The typeof
  // guard keeps this a no-op in the browser, where `process` does not exist.
  if (typeof process !== 'undefined' && process.env?.HF_TOKEN) {
    return { Authorization: `Bearer ${process.env.HF_TOKEN.trim()}` };
  }
  try {
    const token = useProviderStore.getState().getHFToken().trim();
    return token ? { Authorization: `Bearer ${token}` } : {};
  } catch {
    return {};
  }
}

/**
 * Authoritative total parameter count from HF safetensors metadata (the
 * `/api/models/{id}` endpoint exposes it publicly, even for gated repos). This
 * is ground truth — independent of whether/how we reconstruct the architecture.
 * Returns undefined when the model ships no safetensors or the call fails.
 * Browser HTTP cache dedupes the repeated calls across an import.
 */
async function fetchHFRealParamCount(
  modelId: string,
  headers: Record<string, string>,
): Promise<number | undefined> {
  try {
    const r = await fetch(`https://huggingface.co/api/models/${modelId}`, { headers });
    if (!r.ok) return undefined;
    const info = await r.json();
    const total = info?.safetensors?.total;
    return typeof total === 'number' && total > 0 ? total : undefined;
  } catch {
    return undefined;
  }
}

export interface HFModelInfo {
  modelId: string;
  name: string;
  description?: string;
  architecture?: string;
  // Rich list metadata (present from the search API, used by the gallery).
  downloads?: number;
  likes?: number;
  pipelineTag?: string;
  library?: string;
}

export interface HFModelConfig {
  model_type?: string;
  architectures?: string[];
  hidden_size?: number;
  num_hidden_layers?: number;
  num_attention_heads?: number;
  intermediate_size?: number;
  vocab_size?: number;
  max_position_embeddings?: number;
  hidden_dropout_prob?: number;
  attention_probs_dropout_prob?: number;
  layer_norm_eps?: number;
  initializer_range?: number;
  /**
   * Provenance of this config, so callers can warn when the real config never
   * loaded:
   * - 'config'    — the model's actual config.json (trustworthy dimensions)
   * - 'diffusers' — synthesized from a diffusers model_index.json subfolder
   * - 'fallback'  — config.json was NOT accessible (gated / private / 404), so
   *                 dimensions are a generic family template keyed off the model
   *                 id. The param count and shapes are approximate, NOT the real
   *                 model.
   */
  _configSource?: 'config' | 'diffusers' | 'fallback';
  [key: string]: any; // Allow other config fields
}

/**
 * Fetch model configuration from Hugging Face Hub
 */
/** Known architecture defaults for popular model families when config.json isn't accessible */
const ARCH_DEFAULTS: Record<string, Partial<HFModelConfig>> = {
  // LLM families
  mistral:  { hidden_size: 4096, num_hidden_layers: 32, num_attention_heads: 32, intermediate_size: 14336, vocab_size: 32000, max_position_embeddings: 32768 },
  mixtral:  { hidden_size: 4096, num_hidden_layers: 32, num_attention_heads: 32, intermediate_size: 14336, vocab_size: 32000, max_position_embeddings: 32768 },
  falcon:   { hidden_size: 4544, num_hidden_layers: 32, num_attention_heads: 71, intermediate_size: 18176, vocab_size: 65024, max_position_embeddings: 2048 },
  phi:      { hidden_size: 2048, num_hidden_layers: 24, num_attention_heads: 32, intermediate_size: 8192,  vocab_size: 51200, max_position_embeddings: 2048 },
  phi3:     { hidden_size: 3072, num_hidden_layers: 32, num_attention_heads: 32, intermediate_size: 8192,  vocab_size: 32064, max_position_embeddings: 4096 },
  qwen2:    { hidden_size: 4096, num_hidden_layers: 32, num_attention_heads: 32, intermediate_size: 11008, vocab_size: 151936, max_position_embeddings: 32768 },
  gemma:    { hidden_size: 3072, num_hidden_layers: 28, num_attention_heads: 16, intermediate_size: 24576, vocab_size: 256000, max_position_embeddings: 8192 },
  gemma2:   { hidden_size: 3584, num_hidden_layers: 46, num_attention_heads: 16, intermediate_size: 14336, vocab_size: 256000, max_position_embeddings: 8192 },
  deepseek: { hidden_size: 4096, num_hidden_layers: 32, num_attention_heads: 32, intermediate_size: 11008, vocab_size: 102400, max_position_embeddings: 4096 },
  cohere:   { hidden_size: 8192, num_hidden_layers: 40, num_attention_heads: 64, intermediate_size: 22528, vocab_size: 256000, max_position_embeddings: 8192 },
  // Audio / seq2seq
  whisper:  { hidden_size: 512, num_hidden_layers: 6, num_attention_heads: 8, intermediate_size: 2048, vocab_size: 51865,
              d_model: 512, encoder_layers: 6, decoder_layers: 6, encoder_attention_heads: 8, decoder_attention_heads: 8, encoder_ffn_dim: 2048, decoder_ffn_dim: 2048 } as any,
  wav2vec2: { hidden_size: 768, num_hidden_layers: 12, num_attention_heads: 12, intermediate_size: 3072, vocab_size: 32 },
  // CV families
  swin:     { hidden_size: 96,  num_hidden_layers: 12, num_attention_heads: 3  },
  convnext: { hidden_size: 96,  num_hidden_layers: 12, num_attention_heads: 1  },
  deit:     { hidden_size: 768, num_hidden_layers: 12, num_attention_heads: 12 },
  beit:     { hidden_size: 768, num_hidden_layers: 12, num_attention_heads: 12 },
};

/** Apply known-field normalizations and ARCH_DEFAULTS to fill in missing architecture params */
/**
 * Exported because the `/m/` page generator has to read a committed config
 * snapshot through exactly the path a browser import takes. A generator that
 * normalised differently would publish parameter counts the product does not
 * produce, which is the one thing those pages exist to rule out.
 */
/**
 * Encoder families whose blocks use rotary positions (no learned table) and a
 * gated MLP (3 x D x I: SwiGLU or GeGLU by the declared activation). A family
 * is listed only after its reconstruction was checked against the published
 * `safetensors.total` and moved closer; the two changes go together because
 * dropping the table alone moved 14 of 17 encoders further away (2026-11-04).
 *
 * Measured 2026-11-04 against every record model with a published total:
 * GTE `new` 5 of 5 to within 0.2% (from -7 to -21%; `gte` is the transformers-native
 * name for the same model, snowflake-arctic-embed-m-v2.0 at 305.37M published), nomic_bert 3 dense of 3
 * to 0.0% (from -16 to -20%; the v2 MoE moves -41.6 to -35.8%, its experts are
 * not modelled here), EuroBERT 2 of 2 to 0.0 and +3.0% (from -10.4%),
 * jina_embeddings_v5 2 of 2 closer. ESM-2 is rotary but not gated and went
 * from -0.3% to +32.9%, so it is not listed.
 */
const ROTARY_GATED_ENCODERS = new Set<string>(['modernbert', 'nomic_bert', 'new', 'gte', 'eurobert', 'jina_embeddings_v5']);

export function normalizeAndAugmentConfig(config: HFModelConfig, modelId: string): HFModelConfig {
  const mIdLower = modelId.toLowerCase();

  // 0a. Diffusers configs (a denoiser's own config.json, e.g. google/ddpm-cat-256
  //     "UNet2DModel") identify themselves via `_class_name`, NOT model_type /
  //     architectures. Surface it so the diffusion detection + builder recognise
  //     them; otherwise they fall through to a degenerate generic model and the
  //     eval mis-reads the task as classification.
  const className = (config as any)._class_name;
  if (className && typeof className === 'string') {
    if (!config.model_type) config.model_type = className.toLowerCase();
    if (!config.architectures || config.architectures.length === 0) config.architectures = [className];
    if (/unet|transformer2dmodel|transformer3dmodel|dit|denois|vae|autoencoder/i.test(className)) {
      (config as any)._diffusion = true;
    }
  }

  // 0b. Nemotron-H in the transformers-native spelling. `layers_block_type`
  //     (a list of mamba / attention / moe / mlp) replaced the custom-code
  //     `hybrid_override_pattern` string when NVIDIA moved the 3.5 Lightning
  //     checkpoints into transformers (NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4
  //     at 3ff6a82a: the two spellings describe the identical 52-layer stack).
  //     Every reader here keys on the string, and with the list alone the builder
  //     fell back to a generic stack and derived 105.1B parameters instead of
  //     32.9B, which the public change record then printed as +72B. Fold the
  //     list into the string once, only when every entry is a known block.
  {
    const c = config as any;
    const CH: Record<string, string> = { mamba: 'M', attention: '*', moe: 'E', mlp: '-' };
    const fold = (list: unknown): string | null => {
      if (!Array.isArray(list) || !list.length) return null;
      const out = list.map((x) => CH[String(x).toLowerCase()]);
      return out.every(Boolean) ? out.join('') : null;
    };
    if (typeof c.hybrid_override_pattern !== 'string') {
      const p = fold(c.layers_block_type);
      if (p) c.hybrid_override_pattern = p;
    }
    if (typeof c.mtp_hybrid_override_pattern !== 'string') {
      const p = fold(c.mtp_layers_block_type);
      if (p) c.mtp_hybrid_override_pattern = p;
    }
  }

  // 0. Multimodal / nested configs (e.g. Gemma-4 "gemma4_unified", Gemma-3,
  //    PaliGemma, Llava, Qwen-VL) keep the REAL text-decoder dimensions in a
  //    nested sub-config, NOT at the top level. The top level only has token ids
  //    + sub-config objects, so `hidden_size` is undefined and we'd otherwise
  //    fall back to a generic family template — a confidently-wrong param count
  //    even though config.json loaded fine. Lift the text decoder's fields up so
  //    the builder reconstructs the actual LLM (and reads num_key_value_heads /
  //    head_dim for correct GQA accounting).
  // NOTE: this runs even when a top-level `hidden_size` exists. Multimodal
  // wrappers like Voxtral carry a top-level hidden_size (3072, the projector /
  // embedding dim) while the real decoder DEPTH and FFN width live ONLY inside
  // text_config (num_hidden_layers: 30, intermediate_size: 8192). The old
  // version gated on `!config.hidden_size`, so for those models it skipped the
  // lift and the builder fell back to shallow defaults (12 layers / 3072 ffn) —
  // a ~2.8x param undercount. We never clobber a value already present at the
  // top level, so plain LLMs (no text_config) and models whose top-level fields
  // are already correct are unaffected.
  {
    const NESTED_TEXT_KEYS = ['text_config', 'llm_config', 'language_config',
      'language_model_config', 'decoder_config'];
    for (const k of NESTED_TEXT_KEYS) {
      const sub = (config as any)[k];
      if (sub && typeof sub === 'object' &&
          (sub.hidden_size || sub.d_model || sub.n_embd || sub.num_hidden_layers || sub.num_layers)) {
        for (const [sk, sv] of Object.entries(sub)) {
          if ((config as any)[sk] === undefined || (config as any)[sk] === null) {
            (config as any)[sk] = sv;
          }
        }
        // Remember the text decoder's own model_type (e.g. 'llama' inside a
        // 'llava' wrapper) so decoder detection fires even when the top-level
        // model_type is a multimodal wrapper name.
        if (sub.model_type) (config as any)._textModelType = sub.model_type;
        // gemma-3's published configs omit what Gemma3TextConfig defaults
        // (transformers configuration_gemma3.py): vocab_size 262208, head_dim 256.
        // Without them the embedding fell back to 50257 rows and every gemma-3
        // checkpoint came out ~1.5 to 2.1 GiB light against vLLM's "Model loading took".
        if (sub.model_type === 'gemma3_text') {
          if ((config as any).vocab_size == null) (config as any).vocab_size = 262208;
          if ((config as any).head_dim == null) (config as any).head_dim = 256;
        }
        break;
      }
    }
  }

  // 1. Normalize non-standard field aliases → canonical HFModelConfig fields
  //
  // DistilBERT's four keys (`dim`, `n_layers`, `n_heads`, `hidden_dim`) were all
  // missing from these lists, and the failure was silent in the worst way: none
  // of them resolved, ARCH_DEFAULTS then filled in the BERT family template, and
  // distilbert-base-uncased came back as a 12-layer 108.9M-parameter model. The
  // published checkpoint has 67.0M. A distilled model reported at the size of the
  // model it was distilled FROM is the one answer that makes the tool useless for
  // the question it was asked, and nothing anywhere said a default had been used.
  // Found by diffing derived counts against `safetensors.total` for the 40 models
  // under `public/models/`; see scripts/model-pages.ts.
  if (!config.hidden_size) {
    if ((config as any).d_model)  config.hidden_size = (config as any).d_model;
    else if ((config as any).n_embd) config.hidden_size = (config as any).n_embd;
    else if ((config as any).model_dim) config.hidden_size = (config as any).model_dim;
    else if ((config as any).dim) config.hidden_size = (config as any).dim;
  }
  if (!config.num_hidden_layers) {
    if ((config as any).n_layer)     config.num_hidden_layers = (config as any).n_layer;
    else if ((config as any).n_layers)      config.num_hidden_layers = (config as any).n_layers;
    else if ((config as any).num_layers)    config.num_hidden_layers = (config as any).num_layers;
    else if ((config as any).encoder_layers) config.num_hidden_layers = (config as any).encoder_layers;
    else if ((config as any).num_blocks)    config.num_hidden_layers = (config as any).num_blocks;
  }
  if (!config.num_attention_heads) {
    if ((config as any).n_head)              config.num_attention_heads = (config as any).n_head;
    else if ((config as any).n_heads)        config.num_attention_heads = (config as any).n_heads;
    else if ((config as any).encoder_attention_heads) config.num_attention_heads = (config as any).encoder_attention_heads;
    else if ((config as any).num_heads)      config.num_attention_heads = (config as any).num_heads;
  }
  if (!config.intermediate_size) {
    if ((config as any).n_inner)       config.intermediate_size = (config as any).n_inner;
    else if ((config as any).hidden_dim) config.intermediate_size = (config as any).hidden_dim;
    else if ((config as any).encoder_ffn_dim) config.intermediate_size = (config as any).encoder_ffn_dim;
    else if ((config as any).d_ff)     config.intermediate_size = (config as any).d_ff;
    else if ((config as any).ffn_dim)  config.intermediate_size = (config as any).ffn_dim;
  }

  // 2. If hidden_size still missing, augment from ARCH_DEFAULTS based on model_type OR model ID keywords
  if (!config.hidden_size) {
    const mTypeLower = (config.model_type || '').toLowerCase();
    for (const [key, defs] of Object.entries(ARCH_DEFAULTS)) {
      if (mTypeLower.includes(key) || mIdLower.includes(key)) {
        // Merge: existing config values take priority, defaults fill gaps
        for (const [k, v] of Object.entries(defs)) {
          if ((config as any)[k] === undefined || (config as any)[k] === null) {
            (config as any)[k] = v;
          }
        }
        // Re-run alias normalization after injecting defaults
        if (!config.hidden_size && (config as any).d_model) config.hidden_size = (config as any).d_model;
        break;
      }
    }
  }

  return config;
}

/**
 * Synthesize a denoiser config from a diffusers repo. Diffusers pipelines store
 * the actual neural network (UNet or DiT-style transformer) in a subfolder, with
 * a `model_index.json` at the root naming the components. We read the denoiser's
 * config.json and normalize the wildly inconsistent diffusers field names into
 * the shape our builder expects. Returns null if this isn't a diffusers repo.
 */
async function fetchDiffusersConfig(modelId: string): Promise<HFModelConfig | null> {
  try {
    const miResp = await fetch(`https://huggingface.co/${modelId}/resolve/main/model_index.json`);
    if (!miResp.ok) return null;
    const mi = await miResp.json() as Record<string, unknown>;
    // Prefer the transformer (modern DiT pipelines); fall back to the UNet.
    if (!mi.transformer && !mi.unet) return null;
    const denoiser: 'transformer' | 'unet' = mi.transformer ? 'transformer' : 'unet';

    const subResp = await fetch(`https://huggingface.co/${modelId}/resolve/main/${denoiser}/config.json`);
    if (!subResp.ok) return null;
    const raw = await subResp.json() as Record<string, unknown>;

    const num = (...keys: string[]): number | undefined => {
      for (const k of keys) if (typeof raw[k] === 'number') return raw[k] as number;
      return undefined;
    };
    const className = (raw._class_name as string)
      || (Array.isArray(mi[denoiser]) ? (mi[denoiser] as string[])[1] : undefined)
      || (denoiser === 'unet' ? 'UNet2DConditionModel' : 'Transformer2DModel');

    // Width: diffusers transformers usually expose num_attention_heads ×
    // attention_head_dim; everything else has a direct channel/dim field.
    const heads = num('num_attention_heads');
    const headDim = num('attention_head_dim');
    const hidden = (heads && headDim ? heads * headDim : undefined)
      ?? num('inner_dim', 'cross_attention_dim', 'hidden_size', 'caption_channels', 'joint_attention_dim')
      ?? 1152;
    // Depth: transformers carry num_layers; UNets express depth via block lists,
    // so we leave num_hidden_layers undefined for them (skips the verifier's
    // block-count check, which only applies to transformer stacks).
    const layers = denoiser === 'transformer'
      ? (num('num_layers', 'num_hidden_layers', 'depth') ?? 12)
      : undefined;

    const config = normalizeAndAugmentConfig({
      model_type: denoiser === 'unet' ? 'unet' : 'dit',
      architectures: [className],
      hidden_size: hidden,
      num_hidden_layers: layers,
      num_attention_heads: heads,
      // Use the model's real FFN width when it ships one (Wan: ffn_dim 8960,
      // not hidden×4 = 6144 — the hardcoded ×4 undercounted the MLP by ~260M
      // across 30 layers). Falls back to ×4 only when no width is declared.
      intermediate_size: num('ffn_dim', 'intermediate_size', 'd_ff', 'mlp_dim', 'mlp_ratio') ?? hidden * 4,
    } as HFModelConfig, modelId);

    // Diffusion-specific bits the builder reads off the config object.
    const c = config as Record<string, unknown>;
    c._diffusion = true;
    c._denoiser = denoiser;
    c._diffuser_class = className;
    c.in_channels = num('in_channels') ?? 4;
    c.sample_size = num('sample_size') ?? 64;
    c.patch_size = num('patch_size') ?? 2;
    c.cross_attention_dim = num('cross_attention_dim', 'caption_channels', 'joint_attention_dim', 'text_dim', 'text_embed_dim');
    if (Array.isArray(raw.block_out_channels)) c.block_out_channels = raw.block_out_channels;
    if (typeof raw.layers_per_block === 'number') c.layers_per_block = raw.layers_per_block;

    // MMDiT (SD3 / Flux): dual-stream blocks (image + text) — roughly 2× the
    // params of a single-stream DiT block, plus AdaLN modulation. Flux also adds
    // a stack of single-stream blocks (num_single_layers). Mark it so the
    // builder accounts for both streams instead of undercounting ~2×.
    const classLower = className.toLowerCase();
    if (/sd3|stablediffusion3|sd35|\bflux\b|mmdit/.test(classLower) || typeof raw.joint_attention_dim === 'number') {
      c._mmdit = true;
    }
    const singleLayers = num('num_single_layers');
    if (singleLayers != null) c._num_single_layers = singleLayers;

    // Companion VAE (AutoencoderKL): listed in model_index.json. We append a
    // decoder tower so the latent→image stage (and its ~80M params) is part of
    // the pipeline, not silently dropped.
    if (mi.vae) {
      try {
        const vr = await fetch(`https://huggingface.co/${modelId}/resolve/main/vae/config.json`);
        if (vr.ok) {
          const vraw = await vr.json() as Record<string, unknown>;
          c._vae = {
            in_channels: typeof vraw.in_channels === 'number' ? vraw.in_channels : 3,
            latent_channels: typeof vraw.latent_channels === 'number' ? vraw.latent_channels : ((c.in_channels as number) ?? 4),
            block_out_channels: Array.isArray(vraw.block_out_channels) ? vraw.block_out_channels : [128, 256, 512, 512],
            layers_per_block: typeof vraw.layers_per_block === 'number' ? vraw.layers_per_block : 2,
          };
        }
      } catch { /* VAE optional, skip if unreachable */ }
    }
    return config;
  } catch {
    return null;
  }
}

export async function fetchHFModelConfig(modelId: string): Promise<HFModelConfig | null> {
  try {
    const authHeaders = hfAuthHeaders();
    // 1. Try config.json directly first (most reliable source). A BYOK HF token,
    //    when present, unlocks gated/private repos' real dimensions.
    const configResponse = await fetch(
      `https://huggingface.co/${modelId}/resolve/main/config.json`,
      { headers: authHeaders },
    );
    if (configResponse.ok) {
      const raw = await configResponse.json() as HFModelConfig;
      const config = normalizeAndAugmentConfig(raw, modelId);
      config._configSource = 'config';
      // Also grab the authoritative total param count from HF safetensors
      // metadata. Even when we reconstruct the real config, our per-layer graph
      // is an approximation (dual-encoders, custom blocks, …); showing the true
      // total lets the user see e.g. 153.6M for CLAP instead of trusting the
      // ~113M estimate. Fail-soft: undefined if the model has no safetensors.
      (config as any)._realParamCount = await fetchHFRealParamCount(modelId, authHeaders);
      return config;
    }

    // 1b. Diffusers repos have no root config.json — the denoiser lives in a
    //     transformer/ or unet/ subfolder listed by model_index.json. Synthesize
    //     a config from there so the diffusion builder can reconstruct the graph.
    const diffusion = await fetchDiffusersConfig(modelId);
    if (diffusion) {
      diffusion._configSource = diffusion._configSource ?? 'diffusers';
      return diffusion;
    }

    // 2. Fall back to HF API model card info
    const apiResponse = await fetch(`https://huggingface.co/api/models/${modelId}`, { headers: authHeaders });
    const modelInfo = apiResponse.ok ? await apiResponse.json() : {};

    // 3. Try to infer architecture from model ID + pipeline_tag
    const modelIdLower = modelId.toLowerCase();
    const pipelineTag: string = modelInfo.pipeline_tag ?? '';
    let inferredType = modelInfo.config?.model_type ?? '';

    // Always check ARCH_DEFAULTS keywords — both for model_type and model ID
    // (don't rely solely on pipeline_tag which is often too generic)
    if (!inferredType || !ARCH_DEFAULTS[inferredType]) {
      for (const key of Object.keys(ARCH_DEFAULTS)) {
        if ((inferredType || pipelineTag || modelIdLower).toLowerCase().includes(key) ||
            modelIdLower.includes(key)) {
          inferredType = key;
          break;
        }
      }
    }

    // 4. Fill in defaults from known families
    const defaults = ARCH_DEFAULTS[inferredType] ?? {};
    const config: HFModelConfig = normalizeAndAugmentConfig({
      model_type: inferredType || pipelineTag || 'unknown',
      architectures: modelInfo.config?.architectures ?? [],
      vocab_size: modelInfo.config?.vocab_size,
      ...defaults,
    }, modelId);

    // Still no hidden_size → truly unknown, can't build graph
    if (!config.hidden_size) {
      throw new Error(`Cannot determine architecture for "${modelId}", config.json not accessible and no known defaults`);
    }

    // We never read the real config.json (gated / private / 404); these
    // dimensions are a generic family template keyed off the model id.
    config._configSource = 'fallback';
    // HF publishes the REAL total param count in the safetensors metadata even
    // when config.json is gated. Capture it so we can show the true size (e.g.
    // 27.2B) instead of letting the user believe the template's ~10B — the
    // structure is approximate, but the headline number doesn't have to be.
    const realTotal = modelInfo?.safetensors?.total;
    if (typeof realTotal === 'number' && realTotal > 0) {
      (config as any)._realParamCount = realTotal;
    }
    return config;
  } catch (error) {
    console.error(`Error fetching HF model config for ${modelId}:`, error);
    return null;
  }
}

/**
 * Search for models on Hugging Face Hub
 * Supports filtering by task, library, and other criteria
 */
export async function searchHFModels(
  query: string,
  options?: {
    limit?: number;
    task?: string; // e.g., "text-classification", "image-classification"
    library?: string; // e.g., "pytorch", "tensorflow"
    sort?: 'downloads' | 'likes' | 'modified';
  }
): Promise<HFModelInfo[]> {
  try {
    const limit = options?.limit || 30;
    const sort = options?.sort || 'downloads';
    
    // Build search URL with filters
    const params = new URLSearchParams();
    // Omit an empty search so the API returns the top models by `sort`.
    if (query && query.trim()) params.append('search', query.trim());
    params.append('limit', limit.toString());
    params.append('sort', sort);

    if (options?.task) {
      // HF filters tasks via the `pipeline_tag` parameter.
      params.append('pipeline_tag', options.task);
    }
    if (options?.library) {
      params.append('library', options.library);
    }
    
    const response = await fetch(
      `https://huggingface.co/api/models?${params.toString()}`,
      { headers: hfAuthHeaders() },
    );

    if (!response.ok) {
      throw new Error('Failed to search HF models');
    }
    
    const data = await response.json();
    return data.map((model: any) => ({
      modelId: model.id,
      name: model.id.split('/').pop() || model.id,
      description: model.pipeline_tag || model.tags?.[0] || '',
      architecture: model.config?.architectures?.[0] || model.config?.model_type || model.model_type || '',
      downloads: typeof model.downloads === 'number' ? model.downloads : undefined,
      likes: typeof model.likes === 'number' ? model.likes : undefined,
      pipelineTag: model.pipeline_tag || undefined,
      library: model.library_name || undefined,
    }));
  } catch (error) {
    console.error('Error searching HF models:', error);
    return [];
  }
}

/**
 * Parse Hugging Face model URL and extract model ID
 * Supports formats like:
 * - https://huggingface.co/bert-base-uncased
 * - https://huggingface.co/google/vit-base-patch16-224
 */
/** Returns the model ID string, or throws with a user-readable message. */
export function parseHFModelURL(url: string): string {
  const cleanUrl = url.trim().replace(/\/+$/, '');
  if (!cleanUrl) throw new Error('Enter a HuggingFace URL or model ID (e.g. google/vit-base-patch16-224)');

  // Already a bare model ID like "bert-base-uncased" or "google/vit-base-patch16-224"
  if (!cleanUrl.includes('http')) {
    if (cleanUrl.includes('/') || /^[a-z0-9_-]+$/i.test(cleanUrl)) return cleanUrl;
    throw new Error(`Unrecognized format, try a URL like huggingface.co/org/model or a model ID like "bert-base-uncased"`);
  }

  const patterns = [
    /huggingface\.co\/([^\/]+\/[^\/]+)/,
    /huggingface\.co\/([^\/]+)/,
  ];
  for (const pattern of patterns) {
    const match = cleanUrl.match(pattern);
    if (match) return match[1];
  }

  throw new Error(`Not a valid HuggingFace URL. Expected: https://huggingface.co/org/model-name`);
}

/**
 * Get popular models by category (for quick access)
 */
export async function getPopularModelsByCategory(): Promise<Record<string, HFModelInfo[]>> {
  const categories: Record<string, { task?: string; queries: string[] }> = {
    'NLP - Language Models': {
      task: 'text-generation',
      queries: ['bert', 'roberta', 'gpt', 'llama', 't5', 'bart'],
    },
    'NLP - Classification': {
      task: 'text-classification',
      queries: ['distilbert', 'albert', 'electra'],
    },
    'Computer Vision': {
      task: 'image-classification',
      queries: ['vit', 'resnet', 'efficientnet', 'swin'],
    },
    'Multimodal': {
      queries: ['clip', 'blip', 'vilt'],
    },
    'Audio': {
      task: 'audio-classification',
      queries: ['wav2vec', 'whisper'],
    },
  };
  
  const result: Record<string, HFModelInfo[]> = {};
  
  for (const [category, config] of Object.entries(categories)) {
    const models: HFModelInfo[] = [];
    
    for (const query of config.queries.slice(0, 2)) {
      const searchResults = await searchHFModels(query, {
        limit: 5,
        task: config.task,
        sort: 'downloads',
      });
      models.push(...searchResults);
    }
    
    // Remove duplicates and limit
    const uniqueModels = Array.from(
      new Map(models.map(m => [m.modelId, m])).values()
    ).slice(0, 8);
    
    result[category] = uniqueModels;
  }
  
  return result;
}

/**
 * Build a diffusion denoiser graph (DiT-family transformer or U-Net) into the
 * shared component/connection arrays. Diffusion models aren't a single config
 * the way a BERT is — the denoiser lives in a `transformer/` or `unet/`
 * subfolder of a diffusers repo, so `fetchHFModelConfig` synthesizes a config
 * from there (in_channels, sample_size, patch_size, block_out_channels, …) and
 * this builder turns it into a graph. Both kinds take the same conditioning
 * inputs (timestep + text/context), which is what makes them diffusion models
 * rather than plain vision backbones.
 */
function buildDiffusionDenoiser(a: {
  isUNet: boolean;
  config: HFModelConfig;
  components: MLComponent[];
  connections: ComponentConnection[];
  generateId: () => string;
  generateConnId: () => string;
  lastId: string;
  xPos: number;
  yPos: number;
  verticalSpacing: number;
}): { lastId: string; yPos: number } {
  const { config, components, connections, generateId, generateConnId, xPos, verticalSpacing: vs } = a;
  const cfg = config as Record<string, unknown>;
  let y = a.yPos;

  const node = (
    type: string,
    name: string,
    params: Record<string, unknown>,
    pos: { x: number; y: number },
  ): string => {
    const id = generateId();
    components.push({ id, type: type as MLComponent['type'], name, position: pos, params, inputs: [], outputs: [] });
    return id;
  };
  type Port = 'top' | 'bottom' | 'left' | 'right';
  const link = (from: string, to: string, fromPort: Port = 'bottom', toPort: Port = 'top') =>
    connections.push({ id: generateConnId(), from, to, fromPort, toPort });

  const hidden = config.hidden_size || 1152;
  const heads = config.num_attention_heads || Math.max(1, Math.round(hidden / 64));
  const ffDim = config.intermediate_size || hidden * 4;
  const inCh = (cfg.in_channels as number) ?? 4;
  const patch = (cfg.patch_size as number) ?? 2;
  const ctxDim = (cfg.cross_attention_dim as number) ?? (cfg.caption_channels as number) ?? 768;
  // Text-conditioned DiTs (Wan, PixArt, SD3, Flux) cross-attend to text context
  // in EVERY block; class/adaLN-only DiTs (original DiT-XL) have no cross-attn.
  // Gate on whether a real context dim was declared.
  const hasCrossAttn = ((cfg.cross_attention_dim ?? cfg.caption_channels) != null);
  // MMDiT (SD3/Flux): each joint block runs an image AND a text stream (≈2×
  // params) plus AdaLN modulation. Flux appends single-stream blocks too.
  const isMMDiT = !!cfg._mmdit;
  const numSingleLayers = typeof cfg._num_single_layers === 'number' ? cfg._num_single_layers : 0;

  // ── Conditioning inputs, shared by both denoiser kinds ────────────────────
  // Timestep: scalar → parameter-free sinusoidal embedding (256-d, the node's
  // shape) → MLP to the model width. inFeatures matches the 256 so the linear
  // shape check is clean.
  const TIME_EMBED_DIM = 256;
  const tIn = node('input', 'Timestep', { shape: [TIME_EMBED_DIM] }, { x: xPos + 280, y });
  const tEmb = node('linear', 'TimeEmbed', { inFeatures: TIME_EMBED_DIM, outFeatures: hidden }, { x: xPos + 280, y: y + vs });
  link(tIn, tEmb);
  // Text/context: encoder hidden states → projected to the model width, fed in
  // as the cross-attention key/value source.
  const cIn = node('input', 'TextContext', { shape: [1, 77, ctxDim] }, { x: xPos - 280, y });
  const cProj = node('linear', 'ContextProj', { inFeatures: ctxDim, outFeatures: hidden }, { x: xPos - 280, y: y + vs });
  link(cIn, cProj);
  y += vs * 2;

  let last = a.lastId;

  if (a.isUNet) {
    // ── U-Net: conv encoder ↓ → attention mid → conv decoder ↑ with skips ───
    const blockCh = (cfg.block_out_channels as number[] | undefined)?.length
      ? (cfg.block_out_channels as number[])
      : [320, 640, 1280, 1280];
    const layersPerBlock = (cfg.layers_per_block as number) || 2;
    // Head count that divides the block's channel width (head_dim 64 where it
    // divides cleanly, else a smaller head_dim), so attention passes the
    // embed-dim-divisible-by-heads check at every resolution.
    const headsFor = (ch: number): number => {
      for (const hd of [64, 32, 16, 8]) if (ch % hd === 0) return ch / hd;
      return 1;
    };

    // Timestep + text conditioning enter through the attention blocks (see
    // addCond), NOT via an elementwise add on the main path: a conv feature map
    // [B,C,H,W] and the conditioning vector [B,width] have mismatched shapes, so
    // a graph-level add is invalid and stalls downstream shape inference. Real
    // U-Nets inject the timestep per-ResBlock with a channel-matched projection +
    // spatial broadcast; cross-attention is the shape-consistent stand-in here.
    // attention's output shape follows its first (main) parent, so feeding the
    // conditioning as extra parents conditions the block without altering shapes.
    const addCond = (attnId: string) => {
      link(cProj, attnId, 'bottom', 'right'); // text context (cross-attention K/V)
      link(tEmb, attnId, 'bottom', 'left');   // timestep embedding
    };

    let cur = node('conv2d', 'ConvIn', { outChannels: blockCh[0], kernelSize: 3, stride: 1, padding: 1 }, { x: xPos, y });
    link(last, cur); last = cur; y += vs;

    const skips: string[] = [];
    for (let s = 0; s < blockCh.length; s++) {
      for (let l = 0; l < layersPerBlock; l++) {
        cur = node('conv2d', `Down${s + 1}_Conv${l + 1}`, { outChannels: blockCh[s], kernelSize: 3, stride: 1, padding: 1 }, { x: xPos, y });
        link(last, cur); last = cur; y += vs;
        cur = node('swish', `Down${s + 1}_Act${l + 1}`, {}, { x: xPos, y }); // SiLU == Swish; 'swish' is the registered type
        link(last, cur); last = cur; y += vs;
      }
      if (s >= 1) { // cross-attention at the lower-resolution stages, as in SD U-Nets
        cur = node('multiHeadAttention', `Down${s + 1}_Attn`, { numHeads: headsFor(blockCh[s]), hiddenDim: blockCh[s] }, { x: xPos - 100, y });
        link(last, cur); addCond(cur); last = cur; y += vs;
      }
      skips.push(last);
      if (s < blockCh.length - 1) {
        cur = node('maxpool2d', `Down${s + 1}_Downsample`, { kernelSize: 2, stride: 2, padding: 0 }, { x: xPos, y });
        link(last, cur); last = cur; y += vs;
      }
    }

    const deep = blockCh[blockCh.length - 1];
    cur = node('conv2d', 'Mid_Conv1', { outChannels: deep, kernelSize: 3, stride: 1, padding: 1 }, { x: xPos, y });
    link(last, cur); last = cur; y += vs;
    cur = node('multiHeadAttention', 'Mid_Attn', { numHeads: headsFor(deep), hiddenDim: deep }, { x: xPos - 100, y });
    link(last, cur); addCond(cur); last = cur; y += vs;
    cur = node('conv2d', 'Mid_Conv2', { outChannels: deep, kernelSize: 3, stride: 1, padding: 1 }, { x: xPos, y });
    link(last, cur); last = cur; y += vs;

    for (let s = blockCh.length - 1; s >= 0; s--) {
      if (s < blockCh.length - 1) {
        cur = node('upsample', `Up${s + 1}_Upsample`, { scaleFactor: 2 }, { x: xPos, y });
        link(last, cur); last = cur; y += vs;
      }
      // Concatenate on the channel axis (dim 0 of [C,H,W]); the default last-axis
      // concat would fuse along W and blow the spatial dims up. Up-path spatial
      // mirrors the down-path (upsample ×2 undoes maxpool ÷2) so H/W match the
      // skip exactly, keeping the concat clean.
      cur = node('concatenate', `Up${s + 1}_SkipConcat`, { dim: 0 }, { x: xPos, y });
      link(last, cur, 'bottom', 'left'); link(skips[s], cur, 'bottom', 'right'); last = cur; y += vs;
      for (let l = 0; l < layersPerBlock; l++) {
        cur = node('conv2d', `Up${s + 1}_Conv${l + 1}`, { outChannels: blockCh[s], kernelSize: 3, stride: 1, padding: 1 }, { x: xPos, y });
        link(last, cur); last = cur; y += vs;
        cur = node('swish', `Up${s + 1}_Act${l + 1}`, {}, { x: xPos, y }); // SiLU == Swish
        link(last, cur); last = cur; y += vs;
      }
    }

    cur = node('conv2d', 'ConvOut', { outChannels: inCh, kernelSize: 3, stride: 1, padding: 1 }, { x: xPos, y });
    link(last, cur); last = cur; y += vs;
    return { lastId: last, yPos: y };
  }

  // ── Diffusion Transformer (DiT family): patchify → conditioned transformer
  //    stack → unpatchify. Self-attention over patch tokens; block 1 also takes
  //    the text context as a cross-attention source. ───────────────────────────
  const numLayers = config.num_hidden_layers || 12;

  let cur = node('conv2d', 'PatchEmbed', { outChannels: hidden, kernelSize: patch, stride: patch, padding: 0 }, { x: xPos, y });
  link(last, cur); last = cur; y += vs;

  // MMDiT keeps a persistent text stream alongside the image stream.
  let textLast = cProj;

  for (let i = 0; i < numLayers; i++) {
    // 1) Self-attention over patch tokens.
    const attn = node('multiHeadAttention', `SelfAttn_${i + 1}`, { numHeads: heads, hiddenDim: hidden }, { x: xPos - 100, y });
    link(last, attn);
    // Timestep enters the first block (attention's output shape follows its
    // main parent, so feeding a conditioning vector as an extra parent is
    // shape-safe). Text context is handled by per-block cross-attention below;
    // only fold it into block 0's self-attention when there's no cross-attn.
    if (i === 0) link(tEmb, attn, 'bottom', 'left');
    if (i === 0 && !hasCrossAttn) link(cProj, attn, 'bottom', 'right');
    const add1 = node('add', `Add_${i + 1}_1`, {}, { x: xPos, y: y + 50 });
    link(last, add1, 'bottom', 'left'); link(attn, add1, 'bottom', 'right');
    let blockOut = node('layerNorm', `LayerNorm_${i + 1}_1`, { normalizedShape: hidden }, { x: xPos, y: y + 100 });
    link(add1, blockOut);

    // 2) Text cross-attention (k/v from the projected text context) — one per
    //    block for text-conditioned DiTs. This carries real Q/K/V/O params that
    //    were previously missing (~9.4M × num_layers), the bulk of the undercount.
    if (hasCrossAttn) {
      const xattn = node('multiHeadAttention', `CrossAttn_${i + 1}`, { numHeads: heads, hiddenDim: hidden }, { x: xPos - 100, y: y + 150 });
      link(blockOut, xattn);
      link(cProj, xattn, 'bottom', 'right');
      const addx = node('add', `Add_${i + 1}_x`, {}, { x: xPos, y: y + 200 });
      link(blockOut, addx, 'bottom', 'left'); link(xattn, addx, 'bottom', 'right');
      blockOut = node('layerNorm', `LayerNorm_${i + 1}_x`, { normalizedShape: hidden }, { x: xPos, y: y + 250 });
      link(addx, blockOut);
    }

    // 3) Feed-forward + residual.
    const ff = node('feedForward', `FFN_${i + 1}`, { hiddenDim: hidden, ffDim }, { x: xPos, y: y + 300 });
    link(blockOut, ff);
    const add2 = node('add', `Add_${i + 1}_2`, {}, { x: xPos, y: y + 350 });
    link(blockOut, add2, 'bottom', 'left'); link(ff, add2, 'bottom', 'right');
    const n2 = node('layerNorm', `LayerNorm_${i + 1}_2`, { normalizedShape: hidden }, { x: xPos, y: y + 400 });
    link(add2, n2);

    // MMDiT: a parallel TEXT stream (its own Q/K/V/O + MLP) plus AdaLN
    // modulation from the timestep — the ~2× params a single-stream DiT misses.
    // Both join the image attention as conditioning parents (shape-safe; the
    // attention's output shape follows its main image-token parent).
    if (isMMDiT) {
      const tb = node('transformerBlock', `TextStream_${i + 1}`, { embedDim: hidden, ffDim }, { x: xPos + 240, y: y + 150 });
      link(textLast, tb);
      link(tb, attn);
      textLast = tb;
      const mod = node('linear', `AdaLN_${i + 1}`, { inFeatures: hidden, outFeatures: hidden * 12 }, { x: xPos + 240, y: y + 260 });
      link(tEmb, mod);
      link(mod, attn);
    }

    last = n2; y += vs * 4;
  }

  // Flux-style single-stream blocks after the joint (double-stream) stack.
  for (let i = 0; i < numSingleLayers; i++) {
    const sb = node('transformerBlock', `SingleBlock_${i + 1}`, { embedDim: hidden, ffDim }, { x: xPos, y });
    link(last, sb); last = sb; y += vs;
  }

  cur = node('layerNorm', 'FinalNorm', { normalizedShape: hidden }, { x: xPos, y });
  link(last, cur); last = cur; y += vs;
  cur = node('conv2d', 'Unpatchify', { outChannels: inCh, kernelSize: 1, stride: 1, padding: 0 }, { x: xPos, y });
  link(last, cur); last = cur; y += vs;
  return { lastId: last, yPos: y };
}

/**
 * Build a multimodal encoder tower (vision or audio) as a SIDE BRANCH and return
 * the id of its projector node (which outputs `textHidden`, ready to fuse into
 * the decoder's token stream). Purely additive — it never touches the decoder
 * block loop, so it cannot regress the text param count.
 *
 * Honesty rule (same one that drove the whole importer fix): a full transformer
 * stack is reconstructed ONLY when the sub-config actually ships the internals
 * (num_hidden_layers + num_attention_heads + intermediate_size — Llava /
 * PaliGemma / Qwen-VL do). When it doesn't (e.g. Gemma-4's sparse vision/audio
 * config), we emit ONLY what is specified — the patch/feature embed + a labeled
 * projector — and omit the unknowable encoder body rather than fabricate layers.
 * That contributes the real (small) projector params and honestly under-counts.
 */
function buildModalityTower(a: {
  kind: 'vision' | 'audio';
  mcfg: Record<string, any>;
  textHidden: number;
  components: MLComponent[];
  connections: ComponentConnection[];
  generateId: () => string;
  generateConnId: () => string;
  xPos: number;
  yStart: number;
  /** Tokens one item becomes in the text stream when the top-level config says
   *  so (gemma-3 `mm_tokens_per_image`, gemma-3n `*_soft_tokens_per_image`).
   *  Wins over the patch count: gemma-3 pools 4,096 SigLIP patches to 256. */
  tokensPerItem?: number | null;
}): string {
  const { kind, mcfg, textHidden, components, connections, generateId, generateConnId, xPos } = a;
  let y = a.yStart;
  const SP = 130;
  const connect = (from: string, to: string) =>
    connections.push({ id: generateConnId(), from, to, fromPort: 'bottom', toPort: 'top' });

  const towerDim = mcfg.hidden_size || mcfg.mm_embed_dim || mcfg.audio_embed_dim || mcfg.d_model || textHidden;
  const cap = kind === 'vision' ? 'Vision' : 'Audio';

  // Modality input
  const inId = generateId();
  // Batchless [C, H, W], the convention the shape engine and every shipped
  // template use. A leading batch dim here read as the channel axis, so the
  // vision tower's patchEmbed saw H=3 and produced zero patches.
  const inShape = kind === 'vision'
    ? [mcfg.num_channels || 3, mcfg.image_size || 224, mcfg.image_size || 224]
    : [1, mcfg.num_mel_bins || mcfg.input_features || 128, 1];
  components.push({
    id: inId, type: 'input', name: `${cap} input`,
    position: { x: xPos, y }, params: { shape: inShape }, inputShape: inShape, inputs: [], outputs: [],
  });
  y += SP;

  // Frontend (only what the config specifies)
  const imgSize = mcfg.image_size || 224;
  const patchSize = mcfg.patch_size || 16;
  let cur = inId;
  if (kind === 'vision') {
    const peId = generateId();
    components.push({
      id: peId, type: 'patchEmbed', name: 'PatchEmbed',
      // The registry now derives the patch count from the real upstream feature
      // map and only falls back to `imgSize`, but keep imgSize set: it is what
      // the exporter writes into the generated PyTorch.
      position: { x: xPos, y },
      params: { imgSize, patchSize, embedDim: towerDim, inChans: mcfg.num_channels || 3 },
      inputs: [], outputs: [],
    });
    connect(cur, peId); cur = peId; y += SP;

    // ViT learns an absolute position per patch (plus the class token), and the
    // import emitted none, so a vision tower arrived warning about permutation
    // invariance on a model that positions its patches. Real weights too:
    // 197 x 768 for ViT-B/16.
    const patches = Math.max(1, Math.floor(imgSize / Math.max(1, patchSize)) ** 2) + 1;
    const vpId = generateId();
    components.push({
      id: vpId, type: 'learnedPositionalEmbedding', name: 'Patch_Position_Embedding',
      position: { x: xPos, y },
      params: { maxLen: patches, embedDim: towerDim },
      inputs: [], outputs: [],
    });
    connect(cur, vpId); cur = vpId; y += SP;
  } else {
    const feId = generateId();
    components.push({
      id: feId, type: 'projection', name: 'Audio feature embed',
      position: { x: xPos, y },
      params: { inDim: mcfg.num_mel_bins || mcfg.input_features || 128, outDim: towerDim },
      inputs: [], outputs: [],
    });
    connect(cur, feId); cur = feId; y += SP;
  }

  // Encoder body — reconstructed ONLY when fully specified.
  const nLayers = mcfg.num_hidden_layers || mcfg.num_layers || mcfg.encoder_layers || 0;
  const nHeads = mcfg.num_attention_heads || mcfg.encoder_attention_heads || mcfg.num_heads || 0;
  const ffDim = mcfg.intermediate_size || mcfg.encoder_ffn_dim || mcfg.ffn_dim || 0;
  const hasFullSpec = nLayers > 0 && nHeads > 0 && ffDim > 0;
  if (hasFullSpec) {
    for (let i = 0; i < nLayers; i++) {
      const normId = generateId();
      components.push({
        id: normId, type: 'layerNorm', name: `${cap}_LN_${i + 1}`,
        position: { x: xPos, y }, params: { normalizedShape: towerDim }, inputs: [], outputs: [],
      });
      connect(cur, normId); y += SP;
      const attnId = generateId();
      components.push({
        id: attnId, type: 'multiHeadAttention', name: `${cap}_Attn_${i + 1}`,
        position: { x: xPos, y }, params: { numHeads: nHeads, hiddenDim: towerDim }, inputs: [], outputs: [],
      });
      connect(normId, attnId); y += SP;
      const addId = generateId();
      components.push({
        id: addId, type: 'add', name: `${cap}_Add_${i + 1}`,
        position: { x: xPos, y }, params: {}, inputs: [], outputs: [],
      });
      connect(attnId, addId);
      connections.push({ id: generateConnId(), from: cur, to: addId, fromPort: 'bottom', toPort: 'left' });
      y += SP;
      const ffId = generateId();
      components.push({
        id: ffId, type: 'feedForward', name: `${cap}_FFN_${i + 1}`,
        position: { x: xPos, y }, params: { hiddenDim: towerDim, ffDim }, inputs: [], outputs: [],
      });
      connect(addId, ffId); cur = ffId; y += SP;
    }
  }

  // Projector → text hidden. When the body was omitted, its name flags that the
  // encoder internals were not in the config (so the canvas doesn't imply a
  // complete tower). Output dim = textHidden so the fusion concat passes the
  // merge-shape guardrail.
  const projId = generateId();
  components.push({
    id: projId, type: 'projection',
    name: hasFullSpec ? `${cap} projector` : `${cap} encoder (internals not in config)`,
    position: { x: xPos, y },
    params: { inDim: towerDim, outDim: textHidden, projDim: textHidden },
    inputs: [], outputs: [],
  });
  connect(cur, projId); y += SP;

  // Reshape projected modality features to a rank-3 token sequence
  // [batch, tokens, textHidden] so the downstream concat with the text token
  // stream is well-formed (matches the text embedding's rank). Pure shape op,
  // zero params. Token count is a layout hint, not a learned dimension.
  // The projector pools before the text stream on gemma-3 (4,096 patches to
  // 256 tokens). Taking the patch count there made the decoder run 6,144
  // tokens for a 2,048-token sample and sized a gemma-3-12b LoRA at ~250 GB.
  const tokens = a.tokensPerItem
    || (kind === 'vision'
      ? (mcfg.num_soft_tokens || Math.floor((imgSize / patchSize) ** 2) || 256)
      : (mcfg.num_soft_tokens || 256));
  const rsId = generateId();
  components.push({
    id: rsId, type: 'reshape', name: `${cap} tokens`,
    position: { x: xPos, y }, params: { shape: [1, tokens, textHidden] }, inputs: [], outputs: [],
  });
  connect(projId, rsId);
  return rsId;
}

/**
 * Convert HF model config to our component representation
 */
/**
 * The vision families with their own reader in `convertHFConfigToModel`, by
 * `model_type`. Exact names on purpose: `swinv2`, `convnextv2` and
 * `data2vec-vision` differ in ways those readers do not model.
 */
/**
 * What one decoder layer is made of, read from config.json.
 *
 * The decoder builder used to stamp every layer as attention + FFN. That is
 * right for Llama and wrong for every hybrid: Jamba is 28 Mamba layers and 4
 * attention layers, Nemotron-H is a string of single-mixer blocks, Qwen3-Next
 * puts Gated DeltaNet in three of every four layers, Gemma 2/3 window most of
 * their attention, and DeepSeek-V2/V3 attend through a compressed latent. Each
 * of those is declared in the config; this reads the declaration so the graph
 * carries the layer the checkpoint has, and its parameters and cache follow.
 *
 * `mixer` null means the block has no token mixer (a Nemotron-H MLP block);
 * `ffn` null means no FFN sublayer (Mamba blocks, Nemotron-H mixer blocks).
 */
export type DecoderMixerKind = 'attention' | 'sliding' | 'mla' | 'mamba' | 'mamba2' | 'gatedDeltaNet';
export interface DecoderLayerSpec {
  mixer: DecoderMixerKind | null;
  ffn: 'dense' | 'moe' | 'mlp' | null;
  /** Per-layer FFN width when the config lists one per layer (Gemma 3n). */
  ffnWidth?: number;
  /**
   * Per-layer expert width for an MoE block, from a heterogeneous
   * `block_configs` list (Nemotron-H Puzzle: each block names its own
   * `moe_intermediate_size` and there is no top-level one). Separate from
   * `ffnWidth` so a dense per-layer width can never resize an expert.
   */
  expertWidth?: number;
  /** Sliding-window size for a `sliding` mixer. */
  window?: number;
}

function posInt(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) && v > 0 ? v : null;
}

/**
 * The per-layer schedule a decoder config declares. `layerIsMoE` is the
 * builder's existing dense/sparse rule (first_k_dense_replace, mlp_only_layers,
 * decoder_sparse_step); a config with its own period (Jamba) or pattern
 * (Nemotron-H) overrides it. A config that declares none of these returns
 * attention + dense/MoE per layer, which is exactly what was built before.
 */
export function decoderLayerSchedule(
  config: HFModelConfig,
  numLayers: number,
  layerIsMoE: (i: number) => boolean,
): DecoderLayerSpec[] {
  const c = config as any;
  const type = String(c.model_type ?? '').toLowerCase();
  const textType = String(c._textModelType ?? '').toLowerCase();
  const isType = (t: string) => type === t || textType === t;
  const widths: unknown[] | null = Array.isArray(c.intermediate_size) ? c.intermediate_size : null;
  const widthAt = (i: number) => (widths ? posInt(widths[i]) ?? undefined : undefined);

  // Nemotron-H: one character per block. M = Mamba-2, * = attention,
  // - = MLP, E = MoE. Each block is a single pre-norm residual sublayer.
  const pattern = typeof c.hybrid_override_pattern === 'string' ? c.hybrid_override_pattern : null;
  if (pattern && /^[M*\-E]+$/.test(pattern)) {
    const blocks: unknown[] | null = Array.isArray(c.block_configs) && c.block_configs.length === pattern.length ? c.block_configs : null;
    return [...pattern].map((ch, i): DecoderLayerSpec => {
      if (ch === 'M') return { mixer: 'mamba2', ffn: null };
      if (ch === '*') return { mixer: 'attention', ffn: null };
      if (ch === 'E') {
        const w = posInt((blocks?.[i] as Record<string, unknown> | undefined)?.moe_intermediate_size);
        return w != null ? { mixer: null, ffn: 'moe', expertWidth: w } : { mixer: null, ffn: 'moe' };
      }
      return { mixer: null, ffn: 'mlp' };
    });
  }

  // Pure state-space LMs: every block is the mixer alone.
  if (isType('mamba') || isType('falcon_mamba')) return Array.from({ length: numLayers }, () => ({ mixer: 'mamba', ffn: null }));
  if (isType('mamba2')) return Array.from({ length: numLayers }, () => ({ mixer: 'mamba2', ffn: null }));

  const mla = posInt(c.kv_lora_rank) != null && posInt(c.qk_nope_head_dim) != null && posInt(c.v_head_dim) != null;
  const window = posInt(c.sliding_window);
  const slidingOn = window != null && c.use_sliding_window !== false;
  const deltaNet = posInt(c.linear_num_value_heads) != null && posInt(c.linear_num_key_heads) != null;

  // Jamba: attention every attn_layer_period layers at attn_layer_offset,
  // Mamba elsewhere; experts every expert_layer_period at expert_layer_offset.
  const attnPeriod = posInt(c.attn_layer_period);
  const expertPeriod = posInt(c.expert_layer_period);
  const jamba = attnPeriod != null && (isType('jamba') || c.mamba_d_state != null);

  const layerTypes: unknown[] | null = Array.isArray(c.layer_types) && c.layer_types.length === numLayers ? c.layer_types : null;
  // Schedules transformers applies when the config carries no layer_types:
  // Gemma 2 alternates (even layers windowed), Gemma 3 windows five of every
  // six (sliding_window_pattern, default 6), Qwen3-Next makes every
  // full_attention_interval-th layer full attention and the rest DeltaNet.
  const gemma2 = isType('gemma2');
  const gemma3 = isType('gemma3') || isType('gemma3_text');
  const slidingPattern = posInt(c.sliding_window_pattern) ?? (gemma3 ? 6 : gemma2 ? 2 : null);
  const fullInterval = posInt(c.full_attention_interval);

  const mixerAt = (i: number): DecoderMixerKind => {
    if (jamba) return i % attnPeriod! === (Number(c.attn_layer_offset) || 0) ? 'attention' : 'mamba';
    let kind: 'full' | 'sliding' | 'linear' = 'full';
    if (layerTypes) {
      const t = String(layerTypes[i]);
      kind = t === 'sliding_attention' ? 'sliding' : t === 'linear_attention' ? 'linear' : 'full';
    } else if (fullInterval != null && deltaNet) {
      kind = (i + 1) % fullInterval === 0 ? 'full' : 'linear';
    } else if (slidingPattern != null && (gemma2 || gemma3 || c.sliding_window_pattern != null)) {
      kind = (i + 1) % slidingPattern === 0 ? 'full' : 'sliding';
    }
    if (kind === 'linear' && deltaNet) return 'gatedDeltaNet';
    if (kind === 'sliding' && slidingOn) return 'sliding';
    return mla ? 'mla' : 'attention';
  };
  const ffnAt = (i: number): DecoderLayerSpec['ffn'] => {
    if (jamba && expertPeriod != null) {
      const n = Number(c.num_experts ?? c.num_local_experts ?? 0);
      return n > 1 && i % expertPeriod === (Number(c.expert_layer_offset) || 0) ? 'moe' : 'dense';
    }
    return layerIsMoE(i) ? 'moe' : 'dense';
  };

  return Array.from({ length: numLayers }, (_, i) => {
    const mixer = mixerAt(i);
    const spec: DecoderLayerSpec = { mixer, ffn: ffnAt(i) };
    const w = widthAt(i);
    if (w != null) spec.ffnWidth = w;
    if (mixer === 'sliding') spec.window = window!;
    return spec;
  });
}

/**
 * Multi-token-prediction modules the checkpoint stores beside the decoder.
 * DeepSeek-V3 declares them (`num_nextn_predict_layers`); Qwen3-Next ships one
 * (`mtp.*` in its safetensors index) with no config field, so the model type
 * is the declaration there. They hold real weights (11.5B unique in V3), so a
 * count without them is low by exactly that much.
 */
export function mtpModuleCount(config: HFModelConfig): number {
  const c = config as any;
  const declared = posInt(c.num_nextn_predict_layers) ?? posInt(c.mtp_num_hidden_layers) ?? posInt(c.num_mtp_layers);
  if (declared != null) return declared;
  const type = String(c._textModelType ?? c.model_type ?? '').toLowerCase();
  return type === 'qwen3_next' ? 1 : 0;
}

/**
 * Config-declared mechanisms the graph does not carry, one sentence each.
 * The /m/ page and the CLI print these beside the count, so a gap reads as a
 * named omission rather than as a wrong number with no explanation.
 */
export function notModelledFor(config: HFModelConfig): string[] {
  const c = config as any;
  const out: string[] = [];
  const pl = posInt(c.hidden_size_per_layer_input);
  const plVocab = posInt(c.vocab_size_per_layer_input);
  const L = posInt(c.num_hidden_layers);
  if (pl != null && plVocab != null && L != null) {
    out.push(`Per-layer input embeddings (vocab_size_per_layer_input ${plVocab} x ${L} layers x ${pl}, about ${(plVocab * L * pl / 1e9).toFixed(2)}B parameters) are not in the graph.`);
  }
  if (posInt(c.altup_num_inputs) != null) out.push(`AltUp (altup_num_inputs ${c.altup_num_inputs}: parallel residual streams with per-layer predict/correct coefficients) is not in the graph.`);
  if (posInt(c.laurel_rank) != null) out.push(`LAuReL low-rank residual branches (laurel_rank ${c.laurel_rank}) are not in the graph.`);
  if (posInt(c.num_kv_shared_layers) != null) out.push(`The last ${c.num_kv_shared_layers} layers reuse an earlier layer's KV cache (num_kv_shared_layers); the KV figure counts a cache for every attention layer, so it is high.`);
  if ([c.model_type, c._textModelType].some(t => String(t ?? '').toLowerCase() === 'qwen3_next')) {
    out.push('Full-attention layers carry an output gate (q_proj is twice the query width); the graph counts plain GQA projections, about 8M parameters low per attention layer.');
  }
  return out;
}

export type HFVisionFamily = 'convnext' | 'dinov2' | 'swin' | 'beit';
export function hfVisionFamilyOf(modelType: string | undefined): HFVisionFamily | null {
  const t = String(modelType ?? '').toLowerCase();
  if (t === 'convnext') return 'convnext';
  if (t === 'dinov2' || t === 'dinov2_with_registers') return 'dinov2';
  if (t === 'swin') return 'swin';
  if (t === 'beit') return 'beit';
  return null;
}

export function convertHFConfigToModel(
  modelId: string,
  config: HFModelConfig
): { components: MLComponent[]; connections: ComponentConnection[] } {
  const components: MLComponent[] = [];
  const connections: ComponentConnection[] = [];
  
  const generateId = () => `comp-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`;
  const generateConnId = () => `conn-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`;
  // Side branches that end in their own output (multi-token-prediction heads).
  const extraOutputs: { from: string; name: string }[] = [];
  
  let yPos = 50;
  const xPos = 200;
  const verticalSpacing = 200; // Increased spacing to avoid overlap
  
  // Determine model architecture from config
  // Hugging Face config.json contains:
  // - model_type: string (e.g., "bert", "gpt2", "vit", "resnet")
  // - architectures: string[] (e.g., ["BertModel", "BertForMaskedLM"])
  // We prioritize architectures array as it's more specific
  const architectureClass = config.architectures?.[0] || '';
  const modelType = config.model_type || '';
  
  // Architecture detected: modelType=${modelType}, architectureClass=${architectureClass}
  
  // Add Input component
  const inputId = generateId();
  
  // Determine input shape based on model type
  let inputShape: number[];
  // Diffusion denoisers operate on a latent tensor [batch, C, H, W], not tokens
  // or pixels. Detect early (the synthesizer sets _diffusion; also match the
  // diffusers class names) so the Input node carries the right latent shape.
  const isDiffusionEarly = !!(config as any)._diffusion ||
    /transformer2dmodel|transformer3dmodel|unet2dconditionmodel|unet2dmodel|controlnet|consistency|\bdit\b|mmdit|pixart|\bflux\b|stablediffusion3|sd3transformer|sd35|lumina|\bsana\b|auraflow|hunyuandit|cogview|cogvideo|kandinsky|\bmochi\b|\blatte\b|\bltx\b|ltxvideo|allegro|easyanimate/
      .test((architectureClass + ' ' + modelType).toLowerCase());
  const isViTOrCLIP = architectureClass.toLowerCase().includes('vit') ||
                       modelType.toLowerCase() === 'vit' ||
                       architectureClass.toLowerCase().includes('clip') ||
                       modelType.toLowerCase().includes('clip') ||
                       modelId.toLowerCase().includes('clip');
  if (isDiffusionEarly) {
    // Channels-first WITHOUT a batch dim: conv2dOutputShape (and the pool/
    // upsample shape fns) read [C, H, W], so a leading batch dim would shift H/W
    // and produce garbage (even zero) dims downstream. Latent: [C, H, W].
    const latentCh = (config as any).in_channels ?? 4;
    const latentHW = (config as any).sample_size ?? 64;
    inputShape = [latentCh, latentHW, latentHW];
  } else if (isViTOrCLIP || hfVisionFamilyOf(modelType) === 'dinov2' || hfVisionFamilyOf(modelType) === 'beit') {
    // Vision Transformer or CLIP (and DINOv2 / BEiT, ViT-shaped): batchless [channels, height, width], the
    // convention the shape engine reads. A leading batch 1 is read as the
    // channel axis, and the old token-embedding patch layer then appended the
    // hidden size to all four axes: ViT-B/16 propagated as 3 x 224 x 224 x 768
    // per sample instead of 197 x 768, and planned a ~1.7 TB peak at batch 32.
    const visionCfg = (config as any).vision_config ?? {};
    const imageSize = visionCfg.image_size || (config as any).image_size || 224;
    const numChannels = visionCfg.num_channels || (config as any).num_channels || 3;
    inputShape = [numChannels, imageSize, imageSize];
  } else if (architectureClass.toLowerCase().includes('resnet') || modelType.toLowerCase().includes('resnet') ||
             modelType.toLowerCase() === 'vgg' || architectureClass.toLowerCase().includes('vgg') ||
             modelType.toLowerCase().includes('mobilenet') || modelType.toLowerCase().includes('efficientnet') ||
             modelType.toLowerCase().includes('convnext') || modelType.toLowerCase().includes('swin')) {
    // CNN / vision model: batchless [channels, height, width]. With a leading
    // batch 1 the stem conv read C=1, H=3, W=224, and ResNet-50 propagated
    // [64, 2, 112] out of its first layer instead of [64, 112, 112].
    const imageSize = (config as any).image_size || 224;
    const numChannels = (config as any).num_channels || 3;
    inputShape = [numChannels, imageSize, imageSize];
  } else {
    // NLP models: token ids [batch, seq_len]; the embedding layer appends
    // hidden_size, so the input must not carry it.
    inputShape = [1, config.max_position_embeddings || 512];
  }
  
  components.push({
    id: inputId,
    type: 'input',
    name: isDiffusionEarly ? 'Latent' : 'Input',
    position: { x: xPos, y: yPos },
    params: { shape: inputShape },
    inputs: [],
    outputs: [],
    inputShape: inputShape,
  });
  
  yPos += verticalSpacing;
  let lastId = inputId;
  
  // Handle different model architectures based on architecture class name or model type
  const archLower = architectureClass.toLowerCase();
  const typeLower = modelType.toLowerCase();
  
  const modelIdLower = modelId.toLowerCase();

  // Check for CLIP models (which contain ViT components)
  const isCLIP = archLower.includes('clip') || typeLower.includes('clip') || modelIdLower.includes('clip');

  const ENCODER_DECODER_TYPES = ['t5', 'mt5', 'bart', 'mbart', 'pegasus', 'marian', 'whisper', 'wav2vec2'];
  const isEncoderDecoder = ENCODER_DECODER_TYPES.some(
    t => typeLower.includes(t) || archLower.includes(t) || modelIdLower.includes(t)
  );

  // Decoder-only / autoregressive LLMs — expanded to cover modern families
  const GPT_LIKE_TYPES = ['gpt', 'gpt2', 'gpt_neo', 'gpt_neox', 'gptj', 'gpt-j', 'codegen',
    'llama', 'llama2', 'llama3', 'opt', 'bloom', 'falcon', 'mistral', 'mixtral', 'phi', 'phi3',
    'qwen', 'qwen2', 'gemma', 'gemma2', 'deepseek', 'cohere', 'olmo', 'starcoder', 'codellama',
    'yi', 'internlm', 'baichuan', 'aquila', 'chatglm', 'stablelm', 'mpt', 'pythia',
    // Decoder-only multimodal LLMs (image/audio tokens fused into the text
    // stream). Their top-level model_type is a wrapper name, so list them here;
    // the nested text decoder's model_type is also matched via _textModelType.
    'llava', 'paligemma', 'idefics', 'mllama', 'internvl', 'smolvlm', 'pixtral', 'minicpm'];
  // Diffusion denoisers (DiT-family transformers or U-Nets). Authoritative when
  // the config was synthesized from a diffusers repo (_diffusion); otherwise
  // matched by the diffusers class names. UNet vs transformer picks the builder.
  const isDiffusion = !!(config as any)._diffusion ||
    /transformer2dmodel|transformer3dmodel|unet2dconditionmodel|unet2dmodel|controlnet|consistency|\bdit\b|mmdit|pixart|\bflux\b|stablediffusion3|sd3transformer|sd35|lumina|\bsana\b|auraflow|hunyuandit|cogview|cogvideo|kandinsky|\bmochi\b|\blatte\b|\bltx\b|ltxvideo|allegro|easyanimate/
      .test(archLower + ' ' + typeLower);
  const denoiserKind: 'unet' | 'transformer' =
    ((config as any)._denoiser as 'unet' | 'transformer' | undefined) ||
    (archLower.includes('unet') || typeLower === 'unet'
      || archLower.includes('controlnet') || archLower.includes('consistency')
      ? 'unet' : 'transformer');
  const isUNet = isDiffusion && denoiserKind === 'unet';

  const textTypeLower = String((config as any)._textModelType ?? '').toLowerCase();
  const isGPTLike = !isCLIP && !isEncoderDecoder && !isDiffusion && (
    GPT_LIKE_TYPES.some(t => typeLower.includes(t) || archLower.includes(t) || textTypeLower.includes(t)) ||
    GPT_LIKE_TYPES.some(t => modelIdLower.includes(t)) ||
    // Fallback: any `*ForCausalLM` architecture is a decoder-only LM even when
    // its family isn't in the keyword list (e.g. MoonshotKimiaForCausalLM). The
    // decoder builder then reads hidden_act (→ SwiGLU) and num_key_value_heads
    // (→ GQA) from the config, so it isn't undercounted by the generic path.
    archLower.endsWith('forcausallm')
  );

  // Modern decoder LLMs use a GATED MLP (SwiGLU / GeGLU = 3 weight matrices:
  // gate, up, down) and Grouped-Query Attention with a head_dim that can be
  // DECOUPLED from hidden_size/num_heads (e.g. Gemma's 256). Emitting plain
  // `feedForward` (2 matrices) + `multiHeadAttention` (4d²) for these
  // undercounts params badly — for Gemma the gate matrix alone is ~1/3 of the
  // (dominant) FFN cost. Detect the family so the decoder builder below picks
  // `swiglu` + `groupedQueryAttention` instead.
  const GATED_DECODER_STEMS = ['llama', 'mistral', 'mixtral', 'qwen', 'gemma', 'phi3', 'phi4',
    'deepseek', 'cohere', 'command', 'starcoder2', 'olmo', 'stablelm', 'yi', 'baichuan',
    'internlm', 'minicpm', 'granite', 'aquila', 'chatglm'];
  const actLower = String((config as any).hidden_act ?? (config as any).hidden_activation ?? '').toLowerCase();
  const isGatedDecoder = GATED_DECODER_STEMS.some(t => typeLower.includes(t) || modelIdLower.includes(t)) ||
    /silu|swish|geglu|swiglu/.test(actLower);

  const BERT_LIKE_TYPES = ['bert', 'roberta', 'distilbert', 'albert', 'electra', 'deberta',
    'xlnet', 'camembert', 'xlm', 'flaubert', 'funnel', 'layoutlm', 'mpnet', 'squeezebert'];
  const isBERTLike = !isCLIP && !isEncoderDecoder && !isGPTLike && !isDiffusion && (
                     BERT_LIKE_TYPES.some(t => archLower.includes(t) || typeLower.includes(t)) ||
                     // Generic encoder: has hidden_size/layers/heads but no decoder indicators
                     (config.hidden_size && config.num_hidden_layers && config.num_attention_heads &&
                      !archLower.includes('vit') && !typeLower.includes('vit') &&
                      !archLower.includes('resnet') && !typeLower.includes('resnet')));

  // Conformer-CTC ASR (NVIDIA Parakeet / NeMo Conformer, Wav2Vec2-Conformer).
  // These configs often omit the standard hidden_size/num_layers fields, so
  // they would otherwise fall through to an empty graph. Build a representative
  // ASR encoder: mel features -> conv subsampling -> N conformer blocks -> CTC head.
  const isConformerCTC = !isDiffusion && (
    modelIdLower.includes('parakeet') ||
    modelIdLower.includes('conformer') ||
    typeLower.includes('conformer') || archLower.includes('conformer') ||
    ((archLower.includes('ctc') || modelIdLower.includes('ctc')) &&
      !modelIdLower.includes('wav2vec') && !typeLower.includes('wav2vec'))
  );

  const visionFamily = hfVisionFamilyOf(modelType);
  if (visionFamily) {
    // ConvNeXt, DINOv2, Swin and BEiT each have their own reader. Before this
    // they fell to the generic encoder (their configs carry hidden_size,
    // layers and heads, or the family defaults fill them in), which fed the
    // image tensor into a token embedding: every activation multiplied by the
    // pixel count, and a parameter count that described a text model.
    const node = (type: string, name: string, params: Record<string, unknown>, from: string, x = xPos): string => {
      const id = generateId();
      components.push({ id, type: type as MLComponent['type'], name, position: { x, y: yPos }, params, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from, to: id, fromPort: 'bottom', toPort: 'top' });
      yPos += verticalSpacing;
      return id;
    };
    const add = (name: string, residual: string, branch: string): string => {
      const id = generateId();
      components.push({ id, type: 'add', name, position: { x: xPos, y: yPos }, params: {}, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from: residual, to: id, fromPort: 'bottom', toPort: 'left' });
      connections.push({ id: generateConnId(), from: branch, to: id, fromPort: 'bottom', toPort: 'right' });
      yPos += verticalSpacing;
      return id;
    };
    const vc = config as any;
    const numChannels: number = vc.num_channels ?? 3;
    const imageSize: number = vc.image_size ?? 224;
    // What the published checkpoint stores: an `*ForImageClassification`
    // carries a Linear head over id2label; a bare `*Model` backbone does not.
    const numLabels: number | null = /forimageclassification$/.test(archLower)
      ? (vc.id2label ? Object.keys(vc.id2label).length : (vc.num_labels ?? 1000))
      : null;
    /** Mean over tokens, the way HF pools Swin and BEiT: [L, D] -> [D, L] -> [D]. */
    const meanPoolTokens = (from: string): string =>
      node('globalAvgPool1d', 'GlobalAvgPool', {}, node('permute', 'Pool_Transpose', { dims: [1, 0] }, from));

    if (visionFamily === 'convnext') {
      // A conv stem (patch_size x patch_size, stride patch_size) with a
      // channels-first LayerNorm, then stages of ConvNeXt blocks; every stage
      // after the first opens with LayerNorm + a 2x2 stride-2 conv that halves
      // the map and widens the channels. Global average pool, LayerNorm, head.
      const depths: number[] = Array.isArray(vc.depths) ? vc.depths : [3, 3, 9, 3];
      const dims: number[] = Array.isArray(vc.hidden_sizes) ? vc.hidden_sizes : [96, 192, 384, 768];
      const patch: number = vc.patch_size ?? 4;
      let x = node('conv2d', 'Stem_Conv', { inChannels: numChannels, outChannels: dims[0], kernelSize: patch, stride: patch, padding: 0 }, lastId);
      x = node('layerNorm', 'Stem_LayerNorm', { normalizedShape: dims[0] }, x);
      for (let s = 0; s < depths.length; s++) {
        const dim = dims[s] ?? dims[dims.length - 1];
        if (s > 0) {
          const prev = dims[s - 1] ?? dim;
          x = node('layerNorm', `Stage${s + 1}_Downsample_LayerNorm`, { normalizedShape: prev }, x);
          x = node('conv2d', `Stage${s + 1}_Downsample_Conv`, { inChannels: prev, outChannels: dim, kernelSize: 2, stride: 2, padding: 0 }, x);
        }
        for (let b = 0; b < depths[s]; b++) {
          // 7x7 depthwise conv, LayerNorm, 4x pointwise MLP, layer scale, residual: one node.
          x = node('convNeXtBlock', `Stage${s + 1}_Block${b + 1}_ConvNeXt`, { dim, kernelSize: 7, expandRatio: 4 }, x);
        }
      }
      const last = dims[depths.length - 1] ?? dims[dims.length - 1];
      x = node('globalAvgPool2d', 'GlobalAvgPool', {}, x);
      x = node('layerNorm', 'Final_LayerNorm', { normalizedShape: last }, x);
      if (numLabels) x = node('linear', 'Classifier', { inFeatures: last, outFeatures: numLabels }, x);
      lastId = x;
    } else if (visionFamily === 'swin') {
      // Hierarchical: a patch_size patch embedding (4x4 -> 56 x 56 = 3136 tokens
      // at 224), stages of window-attention blocks, and patch merging between
      // stages (2x2 neighbours concatenated, LayerNorm, Linear 4C -> 2C), so the
      // token count quarters and the width doubles. Attention runs inside
      // window_size x window_size windows with a relative position bias table
      // per block, which is why the score memory is per window, not L x L.
      const depths: number[] = Array.isArray(vc.depths) ? vc.depths : [2, 2, 6, 2];
      const heads: number[] = Array.isArray(vc.num_heads) ? vc.num_heads : [3, 6, 12, 24];
      const C0: number = vc.embed_dim ?? 96;
      const patch: number = vc.patch_size ?? 4;
      const win: number = vc.window_size ?? 7;
      const mlpRatio: number = vc.mlp_ratio ?? 4;
      let side = Math.floor(imageSize / patch);
      let tokens = side * side;
      let x = node('patchEmbed', 'PatchEmbedding', { imgSize: imageSize, patchSize: patch, embedDim: C0, inChans: numChannels }, lastId);
      x = node('layerNorm', 'PatchEmbedding_LayerNorm', { normalizedShape: C0 }, x);
      if (vc.use_absolute_embeddings) x = node('learnedPositionalEmbedding', 'Patch_Position_Embedding', { maxLen: tokens, embedDim: C0 }, x);
      let C = C0;
      for (let s = 0; s < depths.length; s++) {
        const h = heads[s] ?? heads[heads.length - 1];
        for (let b = 0; b < depths[s]; b++) {
          const tag = `Stage${s + 1}_Block${b + 1}`;
          const w = Math.min(win, side);
          let n = node('layerNorm', `${tag}_LayerNorm1`, { normalizedShape: C }, x);
          n = node('relativePositionBias', `${tag}_RelPosBias`, { numHeads: h, numBuckets: (2 * w - 1) ** 2 }, n);
          n = node('windowAttention', `${tag}_WindowAttention`, { embedDim: C, numHeads: h, windowSize: w, shifted: b % 2 === 1 }, n);
          x = add(`${tag}_Add1`, x, n);
          n = node('layerNorm', `${tag}_LayerNorm2`, { normalizedShape: C }, x);
          n = node('feedForward', `${tag}_MLP`, { hiddenDim: C, ffDim: Math.round(C * mlpRatio) }, n);
          x = add(`${tag}_Add2`, x, n);
        }
        if (s < depths.length - 1) {
          // Patch merging. The reshape stands for the 2x2 neighbourhood gather:
          // same element count, a quarter of the tokens at four times the width.
          tokens = Math.floor(side / 2) ** 2;
          side = Math.floor(side / 2);
          x = node('reshape', `Stage${s + 1}_PatchMerging_Gather`, { shape: [tokens, 4 * C] }, x);
          x = node('layerNorm', `Stage${s + 1}_PatchMerging_LayerNorm`, { normalizedShape: 4 * C }, x);
          x = node('linear', `Stage${s + 1}_PatchMerging_Reduce`, { inFeatures: 4 * C, outFeatures: 2 * C, bias: false }, x);
          C = 2 * C;
        }
      }
      x = node('layerNorm', 'Final_LayerNorm', { normalizedShape: C }, x);
      x = meanPoolTokens(x);
      if (numLabels) x = node('linear', 'Classifier', { inFeatures: C, outFeatures: numLabels }, x);
      lastId = x;
    } else {
      // DINOv2 and BEiT: ViT-shaped. Patch embedding with a class token, then
      // pre-norm blocks: x + LayerScale(Attn(LN(x))), x + LayerScale(MLP(LN(x))).
      //  - DINOv2 learns absolute positions for 1 + (image / patch)^2 tokens
      //    (1370 at 518 / 14) and, in the `_with_registers` variant, carries
      //    num_register_tokens extra learned tokens after the class token.
      //  - BEiT has no absolute positions by default: each block carries a
      //    relative position bias table, (2 * side - 1)^2 + 3 entries per head
      //    (the 3 are the class-token rows), or one shared table at the stem.
      //    With use_mean_pooling the head reads a LayerNorm over the mean of
      //    the patch tokens instead of a final LayerNorm on every token.
      const D: number = vc.hidden_size ?? 768;
      const L: number = vc.num_hidden_layers ?? 12;
      const H: number = vc.num_attention_heads ?? 12;
      const patch: number = vc.patch_size ?? (visionFamily === 'dinov2' ? 14 : 16);
      const ff: number = vc.intermediate_size ?? Math.round(D * (vc.mlp_ratio ?? 4));
      const side = Math.floor(imageSize / patch);
      const registers: number = visionFamily === 'dinov2' ? (vc.num_register_tokens ?? 0) : 0;
      const layerScale = visionFamily === 'dinov2'
        ? vc.layerscale_value != null
        : (vc.layer_scale_init_value ?? 0) > 0;
      let x = node('patchEmbed', 'PatchEmbedding', {
        imgSize: imageSize, patchSize: patch, embedDim: D, inChans: numChannels, clsToken: true,
        ...(registers > 0 ? { registerTokens: registers } : {}),
      }, lastId);
      // DINOv2's table is 1 + N positions; registers take none. The node is
      // sized to the whole sequence so the exported module can index every
      // token, which over-counts registers x D (4 x 768 on a base model).
      if (visionFamily === 'dinov2' || vc.use_absolute_position_embeddings) {
        x = node('learnedPositionalEmbedding', 'Patch_Position_Embedding', { maxLen: side * side + 1 + registers, embedDim: D }, x);
      }
      const relBuckets = (2 * side - 1) ** 2 + 3;
      const perLayerRel = visionFamily === 'beit' && vc.use_relative_position_bias && !vc.use_shared_relative_position_bias;
      if (visionFamily === 'beit' && vc.use_shared_relative_position_bias) {
        x = node('relativePositionBias', 'Shared_RelPosBias', { numHeads: H, numBuckets: relBuckets }, x);
      }
      const gatedMlp = visionFamily === 'dinov2' && vc.use_swiglu_ffn;
      for (let i = 0; i < L; i++) {
        let n = node('layerNorm', `LayerNorm_${i + 1}_1`, { normalizedShape: D }, x);
        if (perLayerRel) n = node('relativePositionBias', `RelPosBias_${i + 1}`, { numHeads: H, numBuckets: relBuckets }, n);
        n = node('multiHeadAttention', `Attention_${i + 1}`, { numHeads: H, hiddenDim: D }, n);
        if (layerScale) n = node('layerScale', `LayerScale_${i + 1}_1`, { dim: D }, n);
        x = add(`Add_${i + 1}`, x, n);
        n = node('layerNorm', `LayerNorm_${i + 1}_2`, { normalizedShape: D }, x);
        // DINOv2-giant's SwiGLU hidden width: 2/3 of the ratio, rounded up to 8.
        n = gatedMlp
          ? node('swiglu', `FFN_${i + 1}`, { embedDim: D, ffDim: Math.ceil(Math.floor(ff * 2 / 3) / 8) * 8 }, n)
          : node('feedForward', `FFN_${i + 1}`, { hiddenDim: D, ffDim: ff }, n);
        if (layerScale) n = node('layerScale', `LayerScale_${i + 1}_2`, { dim: D }, n);
        x = add(`Add_${i + 1}_2`, x, n);
      }
      if (visionFamily === 'beit' && vc.use_mean_pooling !== false) {
        x = meanPoolTokens(x);
        x = node('layerNorm', 'Pooler_LayerNorm', { normalizedShape: D }, x);
      } else {
        x = node('layerNorm', 'Final_LayerNorm', { normalizedShape: D }, x);
      }
      // DINOv2's classifier reads the class token concatenated with the mean
      // patch token (2D wide); only BEiT's single-width head is built here.
      if (numLabels && visionFamily === 'beit') x = node('linear', 'Classifier', { inFeatures: D, outFeatures: numLabels }, x);
      lastId = x;
    }
  } else if (isConformerCTC) {
    const dModel    = config.hidden_size ?? (config as any).d_model ?? (config as any).encoder_dim ?? 1024;
    const numLayers = config.num_hidden_layers ?? (config as any).num_layers ?? (config as any).n_layers ?? 24;
    const numHeads  = config.num_attention_heads ?? (config as any).n_heads ?? 8;
    const ffDim     = config.intermediate_size ?? dModel * 4;
    const vocab     = config.vocab_size ?? 1025;

    // Mel-spectrogram features
    const melId = generateId();
    components.push({ id: melId, type: 'melSpectrogram', name: 'MelSpectrogram',
      position: { x: xPos, y: yPos }, params: {}, inputs: [], outputs: [] });
    connections.push({ id: generateConnId(), from: lastId, to: melId, fromPort: 'bottom', toPort: 'top' });
    lastId = melId; yPos += verticalSpacing;

    // Conv subsampling — 2x stride-2 conv2d downsamples the spectrogram 4x
    for (let s = 0; s < 2; s++) {
      const subId = generateId();
      components.push({ id: subId, type: 'conv2d', name: `Subsample_Conv${s + 1}`,
        position: { x: xPos, y: yPos },
        params: { outChannels: dModel, kernelSize: 3, stride: 2, padding: 1 }, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from: lastId, to: subId, fromPort: 'bottom', toPort: 'top' });
      lastId = subId; yPos += verticalSpacing;
    }

    // Linear projection to d_model
    const projId = generateId();
    components.push({ id: projId, type: 'linear', name: 'Subsample_Proj',
      position: { x: xPos, y: yPos }, params: { outFeatures: dModel }, inputs: [], outputs: [] });
    connections.push({ id: generateConnId(), from: lastId, to: projId, fromPort: 'bottom', toPort: 'top' });
    lastId = projId; yPos += verticalSpacing;

    // Relative positional encoding
    const posId = generateId();
    components.push({ id: posId, type: 'positionalEncoding', name: 'Rel_PosEnc',
      position: { x: xPos, y: yPos },
      params: { dModel, embedDim: dModel, maxLen: (config as any).max_source_positions ?? 5000 },
      inputs: [], outputs: [] });
    connections.push({ id: generateConnId(), from: lastId, to: posId, fromPort: 'bottom', toPort: 'top' });
    lastId = posId; yPos += verticalSpacing;

    // Conformer blocks (FFN + MHSA + conv module + FFN, half-step residuals)
    for (let i = 0; i < numLayers; i++) {
      const blkId = generateId();
      components.push({ id: blkId, type: 'conformerBlock', name: `Conformer_${i + 1}`,
        position: { x: xPos, y: yPos },
        params: { dModel, numHeads, ffDim }, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from: lastId, to: blkId, fromPort: 'bottom', toPort: 'top' });
      lastId = blkId; yPos += verticalSpacing;
    }

    // CTC linear head → per-frame vocab logits
    const ctcId = generateId();
    components.push({ id: ctcId, type: 'linear', name: 'CTC_Head',
      position: { x: xPos, y: yPos }, params: { inFeatures: dModel, outFeatures: vocab }, inputs: [], outputs: [] });
    connections.push({ id: generateConnId(), from: lastId, to: ctcId, fromPort: 'bottom', toPort: 'top' });
    lastId = ctcId; yPos += verticalSpacing;

  } else if (isDiffusion) {
    const adv = buildDiffusionDenoiser({
      isUNet, config, components, connections,
      generateId, generateConnId, lastId, xPos, yPos, verticalSpacing,
    });
    lastId = adv.lastId;
    yPos = adv.yPos;

    // Companion VAE decoder (AutoencoderKL): denoised latent → image. Previously
    // the VAE was dropped entirely (~50–80M uncounted). We append the decoder
    // (the inference half) so the latent→pixel stage and its params are present.
    const vae = (config as any)._vae as
      { in_channels: number; latent_channels: number; block_out_channels: number[]; layers_per_block: number } | undefined;
    if (vae) {
      const chans = Array.isArray(vae.block_out_channels) && vae.block_out_channels.length
        ? vae.block_out_channels : [128, 256, 512, 512];
      const lpb = vae.layers_per_block || 2;
      const outC = vae.in_channels || 3;
      const conv = (name: string, inC: number, oc: number, k = 3) => {
        const id = generateId();
        components.push({ id, type: 'conv2d', name, position: { x: xPos, y: yPos },
          params: { inChannels: inC, outChannels: oc, kernelSize: k, stride: 1, padding: Math.floor(k / 2) }, inputs: [], outputs: [] });
        connections.push({ id: generateConnId(), from: lastId, to: id, fromPort: 'bottom', toPort: 'top' });
        lastId = id; yPos += verticalSpacing;
      };
      const rev = [...chans].reverse();
      let prev = vae.latent_channels || (config as any).in_channels || 4;
      conv('VAE_ConvIn', prev, rev[0]); prev = rev[0];
      conv('VAE_Mid1', prev, prev); conv('VAE_Mid2', prev, prev);
      rev.forEach((ch, s) => {
        for (let l = 0; l <= lpb; l++) { conv(`VAE_Up${s + 1}_Res${l + 1}`, prev, ch); prev = ch; }
        if (s < rev.length - 1) {
          const upId = generateId();
          components.push({ id: upId, type: 'upsample', name: `VAE_Up${s + 1}_Upsample`,
            position: { x: xPos, y: yPos }, params: { scaleFactor: 2 }, inputs: [], outputs: [] });
          connections.push({ id: generateConnId(), from: lastId, to: upId, fromPort: 'bottom', toPort: 'top' });
          lastId = upId; yPos += verticalSpacing;
        }
      });
      conv('VAE_ConvOut', prev, outC);
    }
  } else if (isBERTLike) {
    // BERT-like architecture
    const numLayers = config.num_hidden_layers || 12;
    const hiddenSize = config.hidden_size || 768;
    const numHeads = config.num_attention_heads || 12;
    const intermediateSize = config.intermediate_size || config.ffn_dim || 3072;
    
    // Add embedding layer (simplified)
    const embeddingId = generateId();
    components.push({
      id: embeddingId,
      type: 'embedding',
      name: 'Embedding',
      position: { x: xPos, y: yPos },
      params: {
        vocabSize: config.vocab_size || 30522,
        embeddingDim: hiddenSize,
        maxSeqLen: config.max_position_embeddings || 512,
      },
      inputs: [],
      outputs: [],
    });
    
    connections.push({
      id: generateConnId(),
      from: lastId,
      to: embeddingId,
      fromPort: 'bottom',
      toPort: 'top',
    });
    
    lastId = embeddingId;
    yPos += verticalSpacing;

    // BERT positions its tokens with a learned absolute table (position_embeddings),
    // and the import emitted nothing at all, so every encoder arrived carrying the
    // advisor's "attention is permutation-invariant" warning against a model that
    // does position its tokens. It also carries real weights: 512 x 768 for base.
    //
    // Rotary encoders hold no such table. ModernBERT's config still says
    // `position_embedding_type: "absolute"` while carrying global_rope_theta /
    // local_rope_theta, and the table it does not have (8192 x 768) is what
    // made its context change read as +5.9M parameters in the change record
    // (audit 2026-11-04).
    //
    // Only for the families in ROTARY_GATED_ENCODERS, which get rotary and the
    // gated MLP together: dropping the table alone moved 14 of 17 published
    // totals further away, because the fake table was offsetting an ungated MLP.
    const encCfg = config as any;
    // Family membership decides, not a rope key: EuroBERT and jina-embeddings-v5
    // configs carry no rope_theta (the default applies) and are rotary all the
    // same. Requiring a key split them into gated-MLP-plus-learned-table, the
    // mixed state the measurement rules out (code review 2026-11-04).
    const encRotary = ROTARY_GATED_ENCODERS.has(String(encCfg.model_type ?? '').toLowerCase());
    const encHeads = Number(encCfg.num_attention_heads) || 12;
    const bertPosId = generateId();
    components.push({
      id: bertPosId,
      type: encRotary ? 'rope' : 'learnedPositionalEmbedding',
      name: encRotary ? 'RoPE' : 'Positional_Embedding',
      position: { x: xPos, y: yPos },
      params: encRotary
        ? { headDim: encCfg.head_dim ?? Math.round(hiddenSize / encHeads), theta: encCfg.global_rope_theta ?? encCfg.rope_theta ?? encCfg.rotary_emb_base ?? 10000 }
        : { maxLen: config.max_position_embeddings || 512, embedDim: hiddenSize },
      inputs: [],
      outputs: [],
    });
    connections.push({ id: generateConnId(), from: lastId, to: bertPosId, fromPort: 'bottom', toPort: 'top' });
    lastId = bertPosId;
    yPos += verticalSpacing;

    // Add transformer blocks
    // Layout strategy: place components vertically with proper spacing to avoid overlap
    // Each transformer layer needs ~450px vertical space
    const layerSpacing = 450; // Total space for each transformer layer
    const componentSpacing = 120; // Space between components within a layer
    
    for (let i = 0; i < numLayers; i++) {
      const layerStartY = yPos;
      
      // Multi-head attention (left side)
      const attentionId = generateId();
      // An encoder whose attention is not hidden-wide (a Qwen3 backbone: 16
      // heads x head_dim 128 = 2048 on a 1024 hidden, 8 KV heads) needs the
      // projections sized from heads and head_dim. jina-embeddings-v5-text-small
      // came out 9.8% light (537.4M against 596.05M published) with them sized
      // from hidden.
      const encHeadDim = Number(encCfg.head_dim) || 0;
      const encKV = Number(encCfg.num_key_value_heads) || numHeads;
      // Only inside the families whose whole block is modelled (ROTARY_GATED_ENCODERS:
      // rotary plus the gated MLP). Decoders that fall back to this path have a
      // two-matrix FFN here, and fixing only their attention moved 12 /m/ rows
      // further from the checkpoint (nemotron-labs-diffusion-8b -7.1% to -17.2%).
      const encGQA = encRotary && ((encHeadDim > 0 && encHeadDim * numHeads !== hiddenSize) || encKV !== numHeads);
      components.push({
        id: attentionId,
        type: encGQA ? 'groupedQueryAttention' : 'multiHeadAttention',
        name: `Attention_${i + 1}`,
        position: { x: xPos - 150, y: layerStartY },
        params: encGQA
          ? { embedDim: hiddenSize, numHeads, numKVHeads: encKV, headDim: encHeadDim || Math.round(hiddenSize / numHeads) }
          : { numHeads, hiddenDim: hiddenSize },
        inputs: [],
        outputs: [],
      });
      
      connections.push({
        id: generateConnId(),
        from: lastId,
        to: attentionId,
        fromPort: 'bottom',
        toPort: 'top',
      });
      
      // Add residual connection (center, below attention)
      const addId = generateId();
      components.push({
        id: addId,
        type: 'add',
        name: `Add_${i + 1}`,
        position: { x: xPos, y: layerStartY + componentSpacing },
        params: {},
        inputs: [],
        outputs: [],
      });
      
      connections.push({
        id: generateConnId(),
        from: lastId,
        to: addId,
        fromPort: 'bottom',
        toPort: 'left',
      });
      connections.push({
        id: generateConnId(),
        from: attentionId,
        to: addId,
        fromPort: 'bottom',
        toPort: 'right',
      });
      
      // LayerNorm after attention
      const norm1Id = generateId();
      components.push({
        id: norm1Id,
        type: 'layerNorm',
        name: `LayerNorm_${i + 1}_1`,
        position: { x: xPos, y: layerStartY + componentSpacing * 2 },
        params: {
          normalizedShape: hiddenSize,
        },
        inputs: [],
        outputs: [],
      });
      
      connections.push({
        id: generateConnId(),
        from: addId,
        to: norm1Id,
        fromPort: 'bottom',
        toPort: 'top',
      });
      
      // Feed forward (center, below norm). ModernBERT's MLP is gated: Wi
      // projects to 2 x intermediate_size and Wo back (GeGLU, 3 x D x I), so a
      // plain two-matrix FFN left it 19.5M short of the checkpoint's 149.7M.
      const ffId = generateId();
      // Same evidence as encRotary (model_type AND a rotary key): the gated MLP
      // and the dropped position table go together or not at all.
      const encAct = String((config as any).hidden_act ?? (config as any).activation_function ?? '');
      const encSwish = /silu|swish|swiglu/i.test(encAct);
      // nomic_bert says its MLP shape in the activation: "swiglu" is gated (v1,
      // v1.5) and "gelu" is a plain two-matrix MLP (v2-moe). Elsewhere in the
      // family set a gelu MLP is GeGLU (ModernBERT).
      const encFamily = String(encCfg.model_type ?? '').toLowerCase();
      const gatedKind = encRotary
        ? (encSwish ? 'swiglu' : encFamily === 'nomic_bert' ? null : 'geglu')
        : null;
      // nomic-embed-text-v2-moe: every second layer (i % moe_every_n_layers == 1,
      // as nomic's contrastors builds it) is 8 experts of that MLP behind a
      // router. With neither modelled it came out 305.3M against 475.3M (-35.8%).
      const encExperts = Number(encCfg.num_experts) || 0;
      const encMoeEvery = Number(encCfg.moe_every_n_layers) || 0;
      const encMoe = encExperts > 1 && encMoeEvery > 0 && i % encMoeEvery === 1;
      components.push({
        id: ffId,
        type: encMoe ? 'moeLayer' : (gatedKind ?? 'feedForward'),
        name: encMoe ? `MoE_${i + 1}` : `FFN_${i + 1}`,
        position: { x: xPos, y: layerStartY + componentSpacing * 3 },
        params: encMoe ? { embedDim: hiddenSize, numExperts: encExperts, expertDim: intermediateSize, topK: Number(encCfg.moe_top_k) || 2, gatedExperts: gatedKind != null }
          : gatedKind === 'swiglu' ? { embedDim: hiddenSize, dim: hiddenSize, intermediateSize }
          : gatedKind === 'geglu' ? { dim: hiddenSize, hiddenDim: intermediateSize } : {
          hiddenDim: hiddenSize,
          ffDim: intermediateSize,
        },
        inputs: [],
        outputs: [],
      });
      
      connections.push({
        id: generateConnId(),
        from: norm1Id,
        to: ffId,
        fromPort: 'bottom',
        toPort: 'top',
      });
      
      lastId = ffId;
      yPos = layerStartY + layerSpacing; // Move to next layer with proper spacing
    }
  } else if (isGPTLike) {
    // GPT-like decoder architecture (autoregressive)
    const numLayers = config.num_hidden_layers || config.n_layer || 12;
    const hiddenSize = config.hidden_size || config.n_embd || 768;
    const numHeads = config.num_attention_heads || config.n_head || 12;
    // Gemma 3n lists one FFN width per layer; the scalar used for MoE and
    // defaults is the first entry, and the schedule carries the rest.
    const intermediateSize: number = (Array.isArray(config.intermediate_size)
      ? Number((config.intermediate_size as unknown[])[0]) || undefined
      : config.intermediate_size) || config.n_inner || config.ffn_dim_hidden || 3072;
    // Grouped-Query Attention: number of KV heads (defaults to full MHA) and the
    // (possibly decoupled) head dim. Gemma/Llama-3/Qwen2 set num_key_value_heads
    // < num_attention_heads; Gemma also sets head_dim independent of hidden/heads.
    const numKVHeads = (config as any).num_key_value_heads ?? (config as any).num_kv_heads ?? numHeads;
    const headDim = (config as any).head_dim ?? (numHeads > 0 ? Math.floor(hiddenSize / numHeads) : 64);
    const useGQA = isGatedDecoder || (config as any).num_key_value_heads != null;
    // Norm family. Every decoder was built with RMSNorm, so GPT-2 imported as a
    // model that does not exist: it is LayerNorm, and so are OPT, Bloom and
    // GPT-Neo. The config says which, and says it twice over: LLaMA-family
    // configs carry rms_norm_eps, classic ones carry layer_norm_epsilon.
    const cfgAny = config as any;
    // Jamba and Nemotron-H are RMSNorm throughout; Nemotron-3 configs carry
    // only layer_norm_epsilon, which would otherwise read as LayerNorm.
    const hybridSSM = typeLower === 'jamba' || typeLower === 'nemotron_h'
      || typeof cfgAny.hybrid_override_pattern === 'string' || cfgAny.attn_layer_period != null;
    const useRMSNorm = cfgAny.rms_norm_eps != null || hybridSSM
      || (isGatedDecoder && cfgAny.layer_norm_epsilon == null && cfgAny.layer_norm_eps == null);
    const normType = useRMSNorm ? 'rmsNorm' : 'layerNorm';
    const normLabel = useRMSNorm ? 'RMSNorm' : 'LayerNorm';
    // Positional scheme. Nothing was emitted at all, so every decoder import
    // arrived with the advisor's "attention is permutation-invariant" warning
    // against a model that positions its tokens perfectly well. RoPE families
    // set rope_theta / rope_scaling; the classic ones learn an absolute table
    // (GPT-2's wpe) sized by max_position_embeddings.
    const useRoPE = useRMSNorm || cfgAny.rope_theta != null || cfgAny.rope_scaling != null;
    const maxPositions = cfgAny.max_position_embeddings ?? cfgAny.n_positions ?? 0;
    // Jamba and Nemotron-H attention carries no positional encoding at all:
    // the Mamba layers order the tokens. Emitting RoPE would describe a model
    // that does not exist. (Nemotron-3 configs keep a rope_theta the modeling
    // code never reads, so the hybrid flag decides, not the key.)
    const noPositional = hybridSSM;

    // Mixture-of-Experts: the per-layer FFN is replaced by N expert FFNs (the
    // bulk of total params). Field names vary across families — gpt-oss uses
    // num_local_experts, Mixtral num_local_experts, DeepSeek/Qwen-MoE
    // n_routed_experts + n_shared_experts. Total params count ALL experts (HF's
    // headline number), not just the top-k active ones.
    const numExperts = (config as any).num_local_experts ?? (config as any).num_experts
      ?? (config as any).n_routed_experts ?? 0;
    const numSharedExperts = (config as any).n_shared_experts ?? (config as any).num_shared_experts ?? 0;
    const expertDim = (config as any).moe_intermediate_size ?? (config as any).expert_intermediate_size ?? intermediateSize;
    const topK = (config as any).num_experts_per_tok ?? (config as any).experts_per_token ?? (config as any).num_experts_per_token;
    const isMoE = numExperts > 1;
    // Many MoE families interleave DENSE layers with expert layers, so MoE is
    // NOT every layer: DeepSeek-V2/V3 keep the first `first_k_dense_replace`
    // dense; Qwen-MoE lists dense layers in `mlp_only_layers` and/or gates on
    // `decoder_sparse_step`. Counting a dense layer as a full expert stack
    // massively OVERcounts (DeepSeek-V3's 3 dense layers ≈ +30B).
    const firstKDense = (config as any).first_k_dense_replace ?? (config as any).first_k_dense ?? 0;
    const mlpOnlyLayers: number[] = Array.isArray((config as any).mlp_only_layers) ? (config as any).mlp_only_layers : [];
    const sparseStep = (config as any).decoder_sparse_step ?? 0;
    const layerIsMoE = (i: number): boolean => {
      if (!isMoE) return false;
      if (i < firstKDense) return false;                                  // dense prefix (DeepSeek)
      if (mlpOnlyLayers.includes(i)) return false;                        // explicit dense layers (Qwen-MoE)
      if (sparseStep > 1 && ((i + 1) % sparseStep) !== 0) return false;   // sparse cadence (Qwen-MoE)
      return true;
    };

    // Similar to BERT but with causal (masked) attention
    // For now, using same structure as BERT - in practice, you'd add causal mask
    // ... (implementation would be similar but with causal attention)
    
    // Add embedding layer
    const embeddingId = generateId();
    components.push({
      id: embeddingId,
      type: 'embedding',
      name: 'Embedding',
      position: { x: xPos, y: yPos },
      params: {
        vocabSize: config.vocab_size || 50257,
        embeddingDim: hiddenSize,
        maxSeqLen: config.max_position_embeddings || config.n_positions || 1024,
      },
      inputs: [],
      outputs: [],
    });
    
    connections.push({
      id: generateConnId(),
      from: lastId,
      to: embeddingId,
      fromPort: 'bottom',
      toPort: 'top',
    });
    
    lastId = embeddingId;
    yPos += verticalSpacing;

    if (!noPositional) {
      const posId = generateId();
      components.push({
        id: posId,
        type: useRoPE ? 'rope' : 'learnedPositionalEmbedding',
        name: useRoPE ? 'RoPE' : 'Positional_Embedding',
        position: { x: xPos, y: yPos },
        params: useRoPE
          ? { headDim, theta: cfgAny.rope_theta ?? 10000 }
          : { maxLen: maxPositions || 1024, embedDim: hiddenSize },
        inputs: [],
        outputs: [],
      });
      connections.push({ id: generateConnId(), from: lastId, to: posId, fromPort: 'bottom', toPort: 'top' });
      lastId = posId;
      yPos += verticalSpacing;
    }

    // Multimodal: build vision / audio encoder towers as SIDE branches and
    // concat their projected tokens into the text token stream BEFORE the
    // decoder blocks (decoder-only multimodal à la Gemma/PaliGemma: image/audio
    // tokens are processed by the same blocks, NOT cross-attention). Purely
    // additive — only the one edge feeding block 0 is rerouted (lastId).
    const visionCfg = (config as any).vision_config;
    const audioCfg = (config as any).audio_config;
    const towerOuts: string[] = [];
    if (visionCfg && typeof visionCfg === 'object') {
      towerOuts.push(buildModalityTower({
        kind: 'vision', mcfg: visionCfg, textHidden: hiddenSize, components, connections,
        generateId, generateConnId, xPos: xPos - 520, yStart: yPos,
        tokensPerItem: posInt((config as any).mm_tokens_per_image) ?? posInt((config as any).vision_soft_tokens_per_image),
      }));
    }
    if (audioCfg && typeof audioCfg === 'object') {
      towerOuts.push(buildModalityTower({
        kind: 'audio', mcfg: audioCfg, textHidden: hiddenSize, components, connections,
        generateId, generateConnId, xPos: xPos + 520, yStart: yPos,
        tokensPerItem: posInt((config as any).audio_soft_tokens_per_image),
      }));
    }
    if (towerOuts.length > 0) {
      const fusionId = generateId();
      components.push({
        id: fusionId, type: 'concatenate', name: 'Multimodal fusion (concat tokens)',
        position: { x: xPos, y: yPos }, params: { dim: 1 }, inputs: [], outputs: [],
      });
      // text tokens + each modality's projected tokens → fused sequence
      connections.push({ id: generateConnId(), from: embeddingId, to: fusionId, fromPort: 'bottom', toPort: 'top' });
      for (const t of towerOuts) {
        connections.push({ id: generateConnId(), from: t, to: fusionId, fromPort: 'bottom', toPort: 'left' });
      }
      lastId = fusionId;
      yPos += verticalSpacing;
    }

    // Add transformer blocks — LLaMA/GPT style (pre-norm, causal)
    // Each block: RMSNorm → mixer → Add(residual) → RMSNorm → FFN → Add(residual).
    // The mixer and FFN of each layer come from the config's own schedule
    // (decoderLayerSchedule); a config that declares none gets attention +
    // dense/MoE in every layer, which is what was always built.
    const layerSpacing = 600;
    const componentSpacing = 120;
    const schedule = decoderLayerSchedule(config, numLayers, layerIsMoE);
    // The token stream entering block 0 (after any multimodal fusion), which is
    // what an MTP module concatenates against: on a multimodal model the raw
    // text embedding is shorter than the fused sequence the decoder carries.
    const streamStartId = lastId;
    const nemotronH = typeof cfgAny.hybrid_override_pattern === 'string';

    // Token-mixer node for one layer. Attention keeps its `Attention_<n>` name
    // in every variant so scope folding treats them alike.
    const mixerNode = (kind: DecoderMixerKind, label: string, window?: number): { type: string; name: string; params: Record<string, any> } => {
      switch (kind) {
        case 'sliding':
          return { type: 'localAttention', name: `Attention_${label}`,
            params: { embedDim: hiddenSize, numHeads, numKVHeads, headDim, windowSize: window } };
        case 'mla': {
          const p: Record<string, any> = {
            embedDim: hiddenSize, numHeads,
            kvLatentDim: cfgAny.kv_lora_rank, ropeHeadDim: cfgAny.qk_rope_head_dim ?? 0,
            qkNopeHeadDim: cfgAny.qk_nope_head_dim, vHeadDim: cfgAny.v_head_dim,
          };
          if (posInt(cfgAny.q_lora_rank) != null) p.qLoraRank = cfgAny.q_lora_rank;
          return { type: 'mla', name: `Attention_${label}`, params: p };
        }
        case 'mamba': {
          const p: Record<string, any> = {
            dModel: hiddenSize,
            dState: cfgAny.mamba_d_state ?? cfgAny.state_size ?? 16,
            dConv: cfgAny.mamba_d_conv ?? cfgAny.conv_kernel ?? 4,
            expand: cfgAny.mamba_expand ?? cfgAny.expand ?? 2,
            dtRank: cfgAny.mamba_dt_rank ?? cfgAny.time_step_rank ?? Math.ceil(hiddenSize / 16),
          };
          const convBias = cfgAny.mamba_conv_bias ?? cfgAny.use_conv_bias;
          const projBias = cfgAny.mamba_proj_bias ?? cfgAny.use_bias;
          if (typeof convBias === 'boolean') p.convBias = convBias;
          if (typeof projBias === 'boolean') p.projBias = projBias;
          return { type: 'mamba', name: `Mamba_${label}`, params: p };
        }
        case 'mamba2': {
          // Nemotron-H prefixes its SSM fields with mamba_ because head_dim is
          // the attention head there; Mamba2ForCausalLM uses the bare names.
          const heads = nemotronH ? cfgAny.mamba_num_heads : (cfgAny.num_heads ?? cfgAny.mamba_num_heads);
          const hd = nemotronH ? cfgAny.mamba_head_dim : (cfgAny.mamba_head_dim ?? cfgAny.head_dim);
          const p: Record<string, any> = {
            dModel: hiddenSize,
            dState: cfgAny.ssm_state_size ?? cfgAny.mamba_state_dim ?? cfgAny.state_size ?? 128,
            expand: posInt(heads) && posInt(hd) ? (heads * hd) / hiddenSize : (cfgAny.expand ?? 2),
            headDim: hd ?? 64,
            chunkSize: cfgAny.chunk_size ?? 256,
          };
          if (posInt(heads) != null) p.numHeads = heads;
          p.nGroups = cfgAny.n_groups ?? cfgAny.mamba_num_groups ?? 1;
          p.dConv = cfgAny.conv_kernel ?? cfgAny.mamba_d_conv ?? 4;
          if (typeof cfgAny.use_conv_bias === 'boolean') p.convBias = cfgAny.use_conv_bias;
          const projBias = cfgAny.mamba_proj_bias ?? cfgAny.use_bias;
          if (typeof projBias === 'boolean') p.projBias = projBias;
          return { type: 'mamba2', name: `Mamba_${label}`, params: p };
        }
        case 'gatedDeltaNet':
          return { type: 'gatedDeltaNet', name: `DeltaNet_${label}`, params: {
            dModel: hiddenSize,
            numHeads: cfgAny.linear_num_value_heads, headDim: cfgAny.linear_value_head_dim ?? 128,
            numKeyHeads: cfgAny.linear_num_key_heads, keyHeadDim: cfgAny.linear_key_head_dim ?? cfgAny.linear_value_head_dim ?? 128,
            convKernel: cfgAny.linear_conv_kernel_dim ?? 4,
          } };
        default:
          return {
            type: useGQA ? 'groupedQueryAttention' : 'multiHeadAttention',
            name: `Attention_${label}`,
            params: useGQA
              ? { embedDim: hiddenSize, numHeads, numKVHeads, headDim }
              : { numHeads, hiddenDim: hiddenSize },
          };
      }
    };

    // FFN node for one layer. MoE layers carry N experts (each a gated FFN) +
    // a router — the dominant param mass. sharedExpertMoE when the family also
    // has always-on shared experts (DeepSeek/Qwen-MoE); plain moeLayer
    // otherwise (gpt-oss, Mixtral). `mlp` is Nemotron-H's plain 2-matrix block.
    const ffnNode = (kind: 'dense' | 'moe' | 'mlp', label: string, width?: number, expertWidth?: number): { type: string; name: string; params: Record<string, any> } => {
      if (kind === 'moe') {
        const eDim = expertWidth ?? expertDim;
        const params: Record<string, any> = numSharedExperts > 0
          ? { embedDim: hiddenSize, numExperts, numSharedExperts, expertDim: eDim, topK }
          : { embedDim: hiddenSize, numExperts, expertDim: eDim, topK };
        if (nemotronH && String(cfgAny.mlp_hidden_act ?? '').toLowerCase() === 'relu2') params.gatedExperts = false;
        const sharedDim = cfgAny.moe_shared_expert_intermediate_size ?? cfgAny.shared_expert_intermediate_size;
        if (numSharedExperts > 0 && posInt(sharedDim) != null && sharedDim !== eDim) params.sharedExpertDim = sharedDim;
        if (numSharedExperts > 0 && posInt(cfgAny.moe_latent_size) != null) params.latentDim = cfgAny.moe_latent_size;
        return { type: numSharedExperts > 0 ? 'sharedExpertMoE' : 'moeLayer', name: `MoE_${label}`, params };
      }
      const I = width ?? intermediateSize;
      if (kind === 'mlp') {
        const params: Record<string, any> = { hiddenDim: hiddenSize, ffDim: I };
        if (cfgAny.mlp_bias === false) params.bias = false;
        return { type: 'feedForward', name: `FFN_${label}`, params };
      }
      // FFN — gated SwiGLU/GeGLU (3 matrices) for modern decoders, plain 2-matrix
      // feed-forward for classic GPT-2. The gate matrix is ~1/3 of the FFN params,
      // so getting this right is what makes the total param count match reality.
      // `dim` is what pythonExporter reads for SwiGLU; `embedDim`/`intermediateSize`
      // are what codeGenerator + paramEstimator read. Emit all three so every
      // consumer resolves the real size (not the 512 literal fallback).
      return isGatedDecoder
        ? { type: 'swiglu', name: `FFN_${label}`, params: { embedDim: hiddenSize, dim: hiddenSize, intermediateSize: I } }
        : { type: 'feedForward', name: `FFN_${label}`, params: { hiddenDim: hiddenSize, ffDim: I } };
    };

    // One pre-norm residual sublayer: norm → node → add(node, skip).
    const sublayer = (node: { type: string; name: string; params: Record<string, any> }, normName: string, addName: string, y: number): void => {
      const skipId = lastId;
      const normId = generateId();
      components.push({
        id: normId, type: normType, name: normName,
        position: { x: xPos, y }, params: { normalizedShape: hiddenSize }, inputs: [], outputs: [],
      });
      connections.push({ id: generateConnId(), from: lastId, to: normId, fromPort: 'bottom', toPort: 'top' });
      const nodeId = generateId();
      components.push({
        id: nodeId, type: node.type as any, name: node.name,
        position: { x: xPos, y: y + componentSpacing }, params: node.params, inputs: [], outputs: [],
      });
      connections.push({ id: generateConnId(), from: normId, to: nodeId, fromPort: 'bottom', toPort: 'top' });
      const addId = generateId();
      components.push({
        id: addId, type: 'add', name: addName,
        position: { x: xPos, y: y + componentSpacing * 2 }, params: {}, inputs: [], outputs: [],
      });
      connections.push({ id: generateConnId(), from: nodeId, to: addId, fromPort: 'bottom', toPort: 'top' });
      connections.push({ id: generateConnId(), from: skipId, to: addId, fromPort: 'bottom', toPort: 'left' });
      lastId = addId;
    };

    const decoderBlock = (spec: DecoderLayerSpec, label: string): void => {
      const layerStartY = yPos;
      if (spec.mixer) sublayer(mixerNode(spec.mixer, label, spec.window), `${normLabel}_${label}_1`, `Add_${label}_attn`, layerStartY);
      if (spec.ffn) sublayer(ffnNode(spec.ffn, label, spec.ffnWidth, spec.expertWidth), `${normLabel}_${label}_2`, `Add_${label}_ffn`, layerStartY + componentSpacing * 3);
      yPos = layerStartY + layerSpacing;
    };

    for (let i = 0; i < schedule.length; i++) decoderBlock(schedule[i], String(i + 1));

    // Multi-token-prediction modules (DeepSeek-V3, Qwen3-Next): a side branch
    // off the last hidden state that ends in its own output, as in the
    // checkpoint. Each module normalises the hidden state and the next token's
    // embedding, concatenates them, projects 2D → D, and runs one full decoder
    // layer (full attention, the model's MoE). DeepSeek-V3 also stores its own
    // copy of the embedding and of the LM head inside the module.
    const mtpCount = mtpModuleCount(config);
    const mainEndId = lastId;
    const mainY = yPos;
    if (mtpCount > 0) {
      // DeepSeek's MTP module stores its own embedding and LM head
      // (model.layers.61.embed_tokens / shared_head.head in V3's index);
      // Qwen3-Next and Nemotron-H share the main model's.
      const deepseekStyle = typeLower.startsWith('deepseek') || textTypeLower.startsWith('deepseek');
      const mtpX = xPos + 520;
      let mtpY = mainY;
      let hiddenId = mainEndId;
      const lastFullAttention = [...schedule].reverse().find(sp => sp.mixer === 'attention' || sp.mixer === 'mla');
      const lastMoE = schedule[schedule.length - 1]?.ffn ?? 'dense';
      for (let m = 0; m < mtpCount; m++) {
        const tag = `MTP_${m + 1}`;
        const push = (type: string, name: string, params: Record<string, any>): string => {
          const id = generateId();
          components.push({ id, type: type as any, name, position: { x: mtpX, y: mtpY }, params, inputs: [], outputs: [] });
          mtpY += verticalSpacing / 2;
          return id;
        };
        const hNorm = push(normType, `${tag}_HiddenNorm`, { normalizedShape: hiddenSize });
        connections.push({ id: generateConnId(), from: hiddenId, to: hNorm, fromPort: 'right', toPort: 'top' });
        let embSrc = streamStartId;
        if (deepseekStyle) {
          embSrc = push('embedding', `${tag}_Embedding`, { vocabSize: config.vocab_size || 50257, embeddingDim: hiddenSize, maxSeqLen: config.max_position_embeddings || 1024 });
          connections.push({ id: generateConnId(), from: inputId, to: embSrc, fromPort: 'right', toPort: 'top' });
        }
        const eNorm = push(normType, `${tag}_EmbeddingNorm`, { normalizedShape: hiddenSize });
        connections.push({ id: generateConnId(), from: embSrc, to: eNorm, fromPort: 'right', toPort: 'top' });
        const cat = push('concatenate', `${tag}_Concat`, { dim: -1 });
        connections.push({ id: generateConnId(), from: eNorm, to: cat, fromPort: 'bottom', toPort: 'top' });
        connections.push({ id: generateConnId(), from: hNorm, to: cat, fromPort: 'bottom', toPort: 'left' });
        const proj = push('linear', `${tag}_Projection`, { inFeatures: 2 * hiddenSize, outFeatures: hiddenSize, bias: false });
        connections.push({ id: generateConnId(), from: cat, to: proj, fromPort: 'bottom', toPort: 'top' });
        lastId = proj;
        const savedY = yPos;
        yPos = mtpY;
        const spec: DecoderLayerSpec = { mixer: lastFullAttention?.mixer ?? 'attention', ffn: lastMoE };
        // Nemotron-H Puzzle declares the MTP block's own expert width in
        // `mtp_block_configs` and has no top-level moe_intermediate_size, so
        // without this the draft block took the dense 21,504 and the checkpoint
        // came out 19.7B heavy (98.0B against about 78B).
        const mtpBlocks: unknown[] | null = Array.isArray((config as any).mtp_block_configs) ? (config as any).mtp_block_configs : null;
        const mtpMoe = mtpBlocks?.find((b) => (b as Record<string, unknown> | null)?.block_type === 'moe') as Record<string, unknown> | undefined;
        const mtpW = posInt(mtpMoe?.moe_intermediate_size);
        if (spec.ffn === 'moe' && mtpW != null) spec.expertWidth = mtpW;
        // The block lands in the MTP column; decoderBlock positions on xPos, so
        // shift what it adds afterwards. Its attention is marked `mtp`: the
        // module is a speculative-decoding draft, so plain decoding neither
        // runs it nor holds its cache, and the KV figure leaves it out.
        const before = components.length;
        decoderBlock(spec, tag);
        for (let k = before; k < components.length; k++) {
          components[k].position.x = mtpX;
          if (components[k].name === `Attention_${tag}`) components[k].params.mtp = true;
        }
        mtpY = yPos;
        yPos = savedY;
        const outNorm = push(normType, `${tag}_Norm`, { normalizedShape: hiddenSize });
        connections.push({ id: generateConnId(), from: lastId, to: outNorm, fromPort: 'bottom', toPort: 'top' });
        let tail = outNorm;
        if (deepseekStyle) {
          tail = push('linear', `${tag}_Head`, { inFeatures: hiddenSize, outFeatures: config.vocab_size || 50257, bias: false });
          connections.push({ id: generateConnId(), from: outNorm, to: tail, fromPort: 'bottom', toPort: 'top' });
        }
        hiddenId = lastId;
        extraOutputs.push({ from: tail, name: `${tag}_Output` });
      }
      lastId = mainEndId;
      yPos = mainY;
    }

    // Final norm + LM head. Gemma/Llama-3/Qwen tie the input embedding to the
    // output head (tie_word_embeddings=true) so there is NO separate matrix.
    // When it is explicitly false (e.g. some Llama, Qwen), the lm_head is a real
    // vocab×hidden matrix the param count would otherwise miss (~2% low).
    if ((config as any).tie_word_embeddings === false) {
      const finalNormId = generateId();
      components.push({
        id: finalNormId, type: normType, name: `Final_${normLabel}`,
        position: { x: xPos, y: yPos }, params: { normalizedShape: hiddenSize }, inputs: [], outputs: [],
      });
      connections.push({ id: generateConnId(), from: lastId, to: finalNormId, fromPort: 'bottom', toPort: 'top' });
      yPos += verticalSpacing;
      const lmHeadId = generateId();
      components.push({
        id: lmHeadId, type: 'linear', name: 'LM_Head',
        position: { x: xPos, y: yPos },
        params: { inFeatures: hiddenSize, outFeatures: config.vocab_size || 50257, bias: false },
        inputs: [], outputs: [],
      });
      connections.push({ id: generateConnId(), from: finalNormId, to: lmHeadId, fromPort: 'bottom', toPort: 'top' });
      lastId = lmHeadId;
      yPos += verticalSpacing;
    } else {
      // Tied: the head is the embedding matrix used a second time. No node
      // (the parameters are already counted, and the structural fingerprint is
      // param-blind and joins the ledger), but the training-memory estimators
      // must still see its seq x vocab output: see tiedHead.ts.
      const emb = components.find(c => c.id === embeddingId);
      if (emb) emb.params = { ...emb.params, tiedHead: true };
    }
  } else if (archLower.includes('vit') || typeLower.includes('vit') || isCLIP ||
             typeLower.includes('swin') || typeLower.includes('deit') || typeLower.includes('beit')) {
    // Vision Transformer or CLIP (which uses ViT for vision)
    // Note: CLIP models may have different config structure, so we check for ViT-like parameters
    
    // For CLIP models, vision config might be nested in vision_config
    const visionConfig = (config as any).vision_config || config;
    
    
    // Extract parameters with better fallback logic
    const imageSize = visionConfig.image_size || (config as any).image_size || 224;
    const patchSize = visionConfig.patch_size || (config as any).patch_size || 16;
    const numPatches = Math.floor((imageSize / patchSize) ** 2);
    
    // Try multiple possible parameter names
    const hiddenSize = visionConfig.hidden_size || 
                       visionConfig.d_model || 
                       (config as any).hidden_size || 
                       (config as any).d_model || 
                       768;
    const numLayers = visionConfig.num_hidden_layers || 
                      visionConfig.num_layers || 
                      visionConfig.encoder_layers ||
                      (config as any).num_hidden_layers || 
                      (config as any).num_layers ||
                      12;
    const numHeads = visionConfig.num_attention_heads || 
                     visionConfig.attention_heads ||
                     visionConfig.n_head ||
                     (config as any).num_attention_heads || 
                     (config as any).attention_heads ||
                     12;
    const intermediateSize = visionConfig.intermediate_size || 
                             visionConfig.ffn_dim || 
                             visionConfig.dim_feedforward ||
                             (config as any).intermediate_size || 
                             (config as any).ffn_dim ||
                             3072;
    
    
    // Patch embedding: a patchSize-stride conv over the image, then the class
    // token prepended, so the sequence is (imageSize / patchSize)^2 + 1 tokens
    // (197 for ViT-B/16). It used to be a token `embedding`, which treats its
    // input as ids and appends the hidden size to every axis of the image.
    const patchEmbedId = generateId();
    components.push({
      id: patchEmbedId,
      type: 'patchEmbed',
      name: 'PatchEmbedding',
      position: { x: xPos, y: yPos },
      params: {
        imgSize: imageSize,
        patchSize,
        embedDim: hiddenSize,
        inChans: visionConfig.num_channels || (config as any).num_channels || 3,
        clsToken: true,
      },
      inputs: [],
      outputs: [],
    });
    
    connections.push({
      id: generateConnId(),
      from: lastId,
      to: patchEmbedId,
      fromPort: 'bottom',
      toPort: 'top',
    });
    
    lastId = patchEmbedId;
    yPos += verticalSpacing;

    // ViT learns one absolute position per patch plus the class token. The
    // import emitted none, so a vision transformer arrived warning about
    // permutation invariance on a model that positions its patches, and short
    // the 197 x 768 those embeddings actually weigh in ViT-B/16.
    const vitPosId = generateId();
    components.push({
      id: vitPosId,
      type: 'learnedPositionalEmbedding',
      name: 'Patch_Position_Embedding',
      position: { x: xPos, y: yPos },
      params: { maxLen: numPatches + 1, embedDim: hiddenSize },
      inputs: [],
      outputs: [],
    });
    connections.push({ id: generateConnId(), from: lastId, to: vitPosId, fromPort: 'bottom', toPort: 'top' });
    lastId = vitPosId;
    yPos += verticalSpacing;

    // Transformer blocks (same as BERT)
    for (let i = 0; i < numLayers; i++) {
      const attentionId = generateId();
      components.push({
        id: attentionId,
        type: 'multiHeadAttention',
        name: `Attention_${i + 1}`,
        position: { x: xPos - 100, y: yPos },
        params: {
          numHeads,
          hiddenDim: hiddenSize,
        },
        inputs: [],
        outputs: [],
      });
      
      connections.push({
        id: generateConnId(),
        from: lastId,
        to: attentionId,
        fromPort: 'bottom',
        toPort: 'top',
      });
      
      // Add residual connection (ViT typically uses pre-norm)
      const addId = generateId();
      components.push({
        id: addId,
        type: 'add',
        name: `Add_${i + 1}`,
        position: { x: xPos, y: yPos + 50 },
        params: {},
        inputs: [],
        outputs: [],
      });
      
      connections.push({
        id: generateConnId(),
        from: lastId,
        to: addId,
        fromPort: 'bottom',
        toPort: 'left',
      });
      connections.push({
        id: generateConnId(),
        from: attentionId,
        to: addId,
        fromPort: 'bottom',
        toPort: 'right',
      });
      
      // LayerNorm
      const norm1Id = generateId();
      components.push({
        id: norm1Id,
        type: 'layerNorm',
        name: `LayerNorm_${i + 1}_1`,
        position: { x: xPos, y: yPos + 100 },
        params: {
          normalizedShape: hiddenSize,
        },
        inputs: [],
        outputs: [],
      });
      
      connections.push({
        id: generateConnId(),
        from: addId,
        to: norm1Id,
        fromPort: 'bottom',
        toPort: 'top',
      });
      
      // Feed forward
      const ffId = generateId();
      components.push({
        id: ffId,
        type: 'feedForward',
        name: `FFN_${i + 1}`,
        position: { x: xPos, y: yPos + 250 },
        params: {
          hiddenDim: hiddenSize,
          ffDim: intermediateSize,
        },
        inputs: [],
        outputs: [],
      });
      
      connections.push({
        id: generateConnId(),
        from: norm1Id,
        to: ffId,
        fromPort: 'bottom',
        toPort: 'top',
      });
      
      // Add residual connection after FFN
      const add2Id = generateId();
      components.push({
        id: add2Id,
        type: 'add',
        name: `Add_${i + 1}_2`,
        position: { x: xPos, y: yPos + 350 },
        params: {},
        inputs: [],
        outputs: [],
      });
      
      connections.push({
        id: generateConnId(),
        from: norm1Id,
        to: add2Id,
        fromPort: 'bottom',
        toPort: 'left',
      });
      connections.push({
        id: generateConnId(),
        from: ffId,
        to: add2Id,
        fromPort: 'bottom',
        toPort: 'right',
      });
      
      // Final LayerNorm
      const norm2Id = generateId();
      components.push({
        id: norm2Id,
        type: 'layerNorm',
        name: `LayerNorm_${i + 1}_2`,
        position: { x: xPos, y: yPos + 400 },
        params: {
          normalizedShape: hiddenSize,
        },
        inputs: [],
        outputs: [],
      });
      
      connections.push({
        id: generateConnId(),
        from: add2Id,
        to: norm2Id,
        fromPort: 'bottom',
        toPort: 'top',
      });
      
      lastId = norm2Id;
      yPos += verticalSpacing * 4;
    }
  } else if (archLower.includes('resnet') || typeLower.includes('resnet')) {
    // ResNet architecture: stem → 4 stages → global avg pool → linear classifier
    //
    // This used to read `config.layers`, which HuggingFace's ResNet config does
    // not have (it is `depths`), so every ResNet imported at ResNet-18's depth.
    // It also built one 3x3 conv per block and no shortcut at all, which is a
    // stack of convolutions rather than a residual network: ResNet-50 arrived as
    // 9 convs and 5.24M parameters against a real 53 and 25.6M.
    const rcfg = config as any;
    const depths: number[] = Array.isArray(rcfg.depths) ? rcfg.depths
      : Array.isArray(rcfg.layers) ? rcfg.layers
      : [2, 2, 2, 2]; // ResNet-18
    // hidden_sizes are the STAGE OUTPUT channels: 4x the inner width for a
    // bottleneck (256/512/1024/2048), the inner width itself for a basic block.
    const isBottleneck = rcfg.layer_type
      ? String(rcfg.layer_type).toLowerCase() === 'bottleneck'
      : (Array.isArray(rcfg.hidden_sizes) ? rcfg.hidden_sizes[0] >= 256 : depths.reduce((a: number, b: number) => a + b, 0) > 8);
    const stageChannels: number[] = Array.isArray(rcfg.hidden_sizes) && rcfg.hidden_sizes.length >= depths.length
      ? rcfg.hidden_sizes
      : (isBottleneck ? [256, 512, 1024, 2048] : [64, 128, 256, 512]);
    const stemChannels: number = rcfg.embedding_size ?? 64;

    // --- Stem: Conv(7x7, 64, stride=2) → BN → ReLU → MaxPool(3x3, stride=2) ---
    const stemConvId = generateId();
    components.push({ id: stemConvId, type: 'conv2d', name: 'Stem_Conv',
      position: { x: xPos, y: yPos },
      params: { outChannels: stemChannels, kernelSize: 7, stride: 2, padding: 3 },
      inputs: [], outputs: [] });
    connections.push({ id: generateConnId(), from: lastId, to: stemConvId, fromPort: 'bottom', toPort: 'top' });
    lastId = stemConvId; yPos += verticalSpacing;

    const stemBnId = generateId();
    components.push({ id: stemBnId, type: 'batchNorm', name: 'Stem_BN',
      position: { x: xPos, y: yPos }, params: {}, inputs: [], outputs: [] });
    connections.push({ id: generateConnId(), from: lastId, to: stemBnId, fromPort: 'bottom', toPort: 'top' });
    lastId = stemBnId; yPos += verticalSpacing;

    const stemReluId = generateId();
    components.push({ id: stemReluId, type: 'relu', name: 'Stem_ReLU',
      position: { x: xPos, y: yPos }, params: {}, inputs: [], outputs: [] });
    connections.push({ id: generateConnId(), from: lastId, to: stemReluId, fromPort: 'bottom', toPort: 'top' });
    lastId = stemReluId; yPos += verticalSpacing;

    const stemPoolId = generateId();
    components.push({ id: stemPoolId, type: 'maxpool2d', name: 'Stem_MaxPool',
      position: { x: xPos, y: yPos },
      params: { kernelSize: 3, stride: 2, padding: 1 }, inputs: [], outputs: [] });
    connections.push({ id: generateConnId(), from: lastId, to: stemPoolId, fromPort: 'bottom', toPort: 'top' });
    lastId = stemPoolId; yPos += verticalSpacing;

    // --- Stages ---
    // A residual block, the way torchvision writes it: the main branch, a
    // shortcut that projects only when the shape changes, and the add that makes
    // the whole thing a ResNet rather than a deep plain net.
    const conv = (name: string, params: Record<string, unknown>, from: string): string => {
      const id = generateId();
      components.push({ id, type: 'conv2d', name, position: { x: xPos, y: yPos }, params, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from, to: id, fromPort: 'bottom', toPort: 'top' });
      yPos += verticalSpacing;
      return id;
    };
    const simple = (type: string, name: string, from: string, x = xPos): string => {
      const id = generateId();
      components.push({ id, type: type as MLComponent['type'], name, position: { x, y: yPos }, params: {}, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from, to: id, fromPort: 'bottom', toPort: 'top' });
      yPos += verticalSpacing;
      return id;
    };

    let prevOutCh = stemChannels;
    for (let stageIdx = 0; stageIdx < depths.length; stageIdx++) {
      const outCh = stageChannels[stageIdx] ?? stageChannels[stageChannels.length - 1];
      const innerCh = isBottleneck ? Math.max(1, Math.floor(outCh / 4)) : outCh;
      const numBlocks = depths[stageIdx] || 1;

      for (let blockIdx = 0; blockIdx < numBlocks; blockIdx++) {
        const tag = `Stage${stageIdx + 1}_Block${blockIdx + 1}`;
        const stride = blockIdx === 0 && stageIdx > 0 ? 2 : 1;
        const blockIn = lastId;

        let mainId: string;
        if (isBottleneck) {
          mainId = conv(`${tag}_Conv1x1_reduce`, { outChannels: innerCh, kernelSize: 1, stride: 1, padding: 0 }, blockIn);
          mainId = simple('batchNorm', `${tag}_BN1`, mainId);
          mainId = simple('relu', `${tag}_ReLU1`, mainId);
          mainId = conv(`${tag}_Conv3x3`, { outChannels: innerCh, kernelSize: 3, stride, padding: 1 }, mainId);
          mainId = simple('batchNorm', `${tag}_BN2`, mainId);
          mainId = simple('relu', `${tag}_ReLU2`, mainId);
          mainId = conv(`${tag}_Conv1x1_expand`, { outChannels: outCh, kernelSize: 1, stride: 1, padding: 0 }, mainId);
          mainId = simple('batchNorm', `${tag}_BN3`, mainId);
        } else {
          mainId = conv(`${tag}_Conv1`, { outChannels: outCh, kernelSize: 3, stride, padding: 1 }, blockIn);
          mainId = simple('batchNorm', `${tag}_BN1`, mainId);
          mainId = simple('relu', `${tag}_ReLU1`, mainId);
          mainId = conv(`${tag}_Conv2`, { outChannels: outCh, kernelSize: 3, stride: 1, padding: 1 }, mainId);
          mainId = simple('batchNorm', `${tag}_BN2`, mainId);
        }

        // The projection shortcut, present only where the identity cannot be
        // added as-is: torchvision's `downsample`, a 1x1 stride-2 conv.
        let shortcutId = blockIn;
        if (stride !== 1 || prevOutCh !== outCh) {
          const dsY = yPos;
          const dsId = generateId();
          components.push({ id: dsId, type: 'conv2d', name: `${tag}_Downsample`,
            position: { x: xPos + 260, y: dsY },
            params: { outChannels: outCh, kernelSize: 1, stride, padding: 0 }, inputs: [], outputs: [] });
          connections.push({ id: generateConnId(), from: blockIn, to: dsId, fromPort: 'bottom', toPort: 'top' });
          const dsBnId = generateId();
          components.push({ id: dsBnId, type: 'batchNorm', name: `${tag}_Downsample_BN`,
            position: { x: xPos + 260, y: dsY + verticalSpacing }, params: {}, inputs: [], outputs: [] });
          connections.push({ id: generateConnId(), from: dsId, to: dsBnId, fromPort: 'bottom', toPort: 'top' });
          shortcutId = dsBnId;
        }

        const addId = generateId();
        components.push({ id: addId, type: 'add', name: `${tag}_Add`,
          position: { x: xPos, y: yPos }, params: {}, inputs: [], outputs: [] });
        connections.push({ id: generateConnId(), from: mainId, to: addId, fromPort: 'bottom', toPort: 'top' });
        connections.push({ id: generateConnId(), from: shortcutId, to: addId, fromPort: 'bottom', toPort: 'left' });
        yPos += verticalSpacing;

        lastId = simple('relu', `${tag}_ReLU_out`, addId);
        prevOutCh = outCh;
      }
    }

    // --- Global Avg Pool → Flatten → Linear ---
    const gapId = generateId();
    components.push({ id: gapId, type: 'globalAvgPool2d', name: 'GlobalAvgPool',
      position: { x: xPos, y: yPos }, params: {}, inputs: [], outputs: [] });
    connections.push({ id: generateConnId(), from: lastId, to: gapId, fromPort: 'bottom', toPort: 'top' });
    lastId = gapId; yPos += verticalSpacing;

    const flatId = generateId();
    components.push({ id: flatId, type: 'flatten', name: 'Flatten',
      position: { x: xPos, y: yPos }, params: {}, inputs: [], outputs: [] });
    connections.push({ id: generateConnId(), from: lastId, to: flatId, fromPort: 'bottom', toPort: 'top' });
    lastId = flatId; yPos += verticalSpacing;

    const numClasses = (config as any).num_labels || (config as any).num_classes || 1000;
    const fcId = generateId();
    components.push({ id: fcId, type: 'linear', name: 'Classifier',
      position: { x: xPos, y: yPos },
      // The last stage's width, not a hard-coded 512: a bottleneck ResNet ends
      // at 2048, and the wrong number both blocked on shape and lost the 2M
      // parameters the classifier actually carries.
      params: { inFeatures: stageChannels[depths.length - 1] ?? stageChannels[stageChannels.length - 1] ?? 512, outFeatures: numClasses },
      inputs: [], outputs: [] });
    connections.push({ id: generateConnId(), from: lastId, to: fcId, fromPort: 'bottom', toPort: 'top' });
    lastId = fcId; yPos += verticalSpacing;

  } else if (typeLower === 'vgg' || archLower.includes('vgg')) {
    // VGG: staged Conv+ReLU(+BN) blocks → MaxPool, then FC classifier
    const depths: number[] = (config as any).depths || [2, 2, 3, 3, 3];
    const outChannels: number[] = (config as any).out_channels || [64, 128, 256, 512, 512];
    const hiddenDim: number = (config as any).hidden_dim || 4096;
    const numClasses: number = (config as any).num_labels || (config as any).output_dim || 1000;
    const useBN: boolean = (config as any).batch_norm || false;

    for (let si = 0; si < depths.length; si++) {
      const outCh = outChannels[si] ?? 64;
      const numConvs = depths[si] ?? 2;
      for (let ci = 0; ci < numConvs; ci++) {
        const convId = generateId();
        components.push({ id: convId, type: 'conv2d', name: `Stage${si + 1}_Conv${ci + 1}`,
          position: { x: xPos, y: yPos },
          params: { outChannels: outCh, kernelSize: 3, stride: 1, padding: 1 },
          inputs: [], outputs: [] });
        connections.push({ id: generateConnId(), from: lastId, to: convId, fromPort: 'bottom', toPort: 'top' });
        lastId = convId; yPos += verticalSpacing;

        if (useBN) {
          const bnId = generateId();
          components.push({ id: bnId, type: 'batchNorm', name: `Stage${si + 1}_BN${ci + 1}`,
            position: { x: xPos, y: yPos }, params: {}, inputs: [], outputs: [] });
          connections.push({ id: generateConnId(), from: lastId, to: bnId, fromPort: 'bottom', toPort: 'top' });
          lastId = bnId; yPos += verticalSpacing;
        }

        const reluId = generateId();
        components.push({ id: reluId, type: 'relu', name: `Stage${si + 1}_ReLU${ci + 1}`,
          position: { x: xPos, y: yPos }, params: {}, inputs: [], outputs: [] });
        connections.push({ id: generateConnId(), from: lastId, to: reluId, fromPort: 'bottom', toPort: 'top' });
        lastId = reluId; yPos += verticalSpacing;
      }

      const poolId = generateId();
      components.push({ id: poolId, type: 'maxpool2d', name: `Stage${si + 1}_MaxPool`,
        position: { x: xPos, y: yPos },
        params: { kernelSize: 2, stride: 2 }, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from: lastId, to: poolId, fromPort: 'bottom', toPort: 'top' });
      lastId = poolId; yPos += verticalSpacing;
    }

    // AdaptiveAvgPool → Flatten → FC1 → ReLU → Dropout → FC2 → ReLU → Dropout → Classifier
    const avgPoolId = generateId();
    components.push({ id: avgPoolId, type: 'adaptiveAvgPool2d', name: 'AdaptiveAvgPool',
      position: { x: xPos, y: yPos }, params: { outputSize: 7 }, inputs: [], outputs: [] });
    connections.push({ id: generateConnId(), from: lastId, to: avgPoolId, fromPort: 'bottom', toPort: 'top' });
    lastId = avgPoolId; yPos += verticalSpacing;

    const flatId = generateId();
    components.push({ id: flatId, type: 'flatten', name: 'Flatten',
      position: { x: xPos, y: yPos }, params: {}, inputs: [], outputs: [] });
    connections.push({ id: generateConnId(), from: lastId, to: flatId, fromPort: 'bottom', toPort: 'top' });
    lastId = flatId; yPos += verticalSpacing;

    const lastOutCh = outChannels[outChannels.length - 1] ?? 512;
    for (let fi = 0; fi < 2; fi++) {
      const inF = fi === 0 ? lastOutCh * 7 * 7 : hiddenDim;
      const fcId = generateId();
      components.push({ id: fcId, type: 'linear', name: `FC${fi + 1}`,
        position: { x: xPos, y: yPos },
        params: { inFeatures: inF, outFeatures: hiddenDim }, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from: lastId, to: fcId, fromPort: 'bottom', toPort: 'top' });
      lastId = fcId; yPos += verticalSpacing;

      const rId = generateId();
      components.push({ id: rId, type: 'relu', name: `FC_ReLU${fi + 1}`,
        position: { x: xPos, y: yPos }, params: {}, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from: lastId, to: rId, fromPort: 'bottom', toPort: 'top' });
      lastId = rId; yPos += verticalSpacing;

      const drId = generateId();
      components.push({ id: drId, type: 'dropout', name: `Dropout${fi + 1}`,
        position: { x: xPos, y: yPos }, params: { dropout: 0.5 }, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from: lastId, to: drId, fromPort: 'bottom', toPort: 'top' });
      lastId = drId; yPos += verticalSpacing;
    }

    const classId = generateId();
    components.push({ id: classId, type: 'linear', name: 'Classifier',
      position: { x: xPos, y: yPos },
      params: { inFeatures: hiddenDim, outFeatures: numClasses }, inputs: [], outputs: [] });
    connections.push({ id: generateConnId(), from: lastId, to: classId, fromPort: 'bottom', toPort: 'top' });
    lastId = classId; yPos += verticalSpacing;

  } else if (isEncoderDecoder && typeLower !== 'whisper') {
    // Encoder-Decoder (T5, BART, etc.)
    const encHiddenSize = config.hidden_size || (config as any).d_model || 768;
    const encNumLayers = (config as any).num_encoder_layers || (config as any).encoder_layers || config.num_hidden_layers || 6;
    const decNumLayers = (config as any).num_decoder_layers || (config as any).decoder_layers || config.num_hidden_layers || 6;
    const numHeads = config.num_attention_heads || (config as any).encoder_attention_heads || 8;
    const ffDim = config.intermediate_size || (config as any).d_ff || (config as any).encoder_ffn_dim || 2048;
    const encX = xPos - 200;
    const decX = xPos + 200;

    // Encoder embedding
    const encEmbId = generateId();
    components.push({ id: encEmbId, type: 'embedding', name: 'Encoder_Embedding',
      position: { x: encX, y: yPos },
      params: { vocabSize: config.vocab_size || 32128, embeddingDim: encHiddenSize, maxSeqLen: config.max_position_embeddings || 512 },
      inputs: [], outputs: [] });
    connections.push({ id: generateConnId(), from: lastId, to: encEmbId, fromPort: 'bottom', toPort: 'top' });
    let encLastId = encEmbId;
    yPos += verticalSpacing;

    // How this family positions its tokens, which the import used to leave out
    // entirely. T5 has no absolute table at all: it learns a relative bias
    // added inside attention (relative_attention_num_buckets is the tell).
    // BART and friends learn an absolute table like BERT.
    const relBuckets = (config as any).relative_attention_num_buckets;
    const encPosId = generateId();
    components.push({
      id: encPosId,
      type: relBuckets != null ? 'relativePositionBias' : 'learnedPositionalEmbedding',
      name: relBuckets != null ? 'Relative_Position_Bias' : 'Encoder_Position_Embedding',
      position: { x: encX, y: yPos },
      params: relBuckets != null
        ? {
            numHeads: (config as any).num_heads ?? (config as any).encoder_attention_heads ?? 8,
            numBuckets: relBuckets,
            maxDistance: (config as any).relative_attention_max_distance ?? 128,
          }
        : { maxLen: config.max_position_embeddings || 1024, embedDim: encHiddenSize },
      inputs: [], outputs: [],
    });
    connections.push({ id: generateConnId(), from: encLastId, to: encPosId, fromPort: 'bottom', toPort: 'top' });
    encLastId = encPosId;
    yPos += verticalSpacing;

    // Encoder layers
    const encLayerSpacing = 350;
    const encCompSpacing = 100;
    for (let i = 0; i < encNumLayers; i++) {
      const ly = yPos + i * encLayerSpacing;
      const eAttnId = generateId();
      components.push({ id: eAttnId, type: 'multiHeadAttention', name: `Enc_Attn_${i + 1}`,
        position: { x: encX, y: ly },
        params: { numHeads, hiddenDim: encHiddenSize }, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from: encLastId, to: eAttnId, fromPort: 'bottom', toPort: 'top' });

      const eAddId = generateId();
      components.push({ id: eAddId, type: 'add', name: `Enc_Add_${i + 1}`,
        position: { x: encX, y: ly + encCompSpacing }, params: {}, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from: encLastId, to: eAddId, fromPort: 'bottom', toPort: 'left' });
      connections.push({ id: generateConnId(), from: eAttnId, to: eAddId, fromPort: 'bottom', toPort: 'right' });

      const eNormId = generateId();
      components.push({ id: eNormId, type: 'layerNorm', name: `Enc_Norm_${i + 1}`,
        position: { x: encX, y: ly + encCompSpacing * 2 },
        params: { normalizedShape: encHiddenSize }, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from: eAddId, to: eNormId, fromPort: 'bottom', toPort: 'top' });

      const eFfId = generateId();
      components.push({ id: eFfId, type: 'feedForward', name: `Enc_FFN_${i + 1}`,
        position: { x: encX, y: ly + encCompSpacing * 3 },
        params: { hiddenDim: encHiddenSize, ffDim }, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from: eNormId, to: eFfId, fromPort: 'bottom', toPort: 'top' });

      encLastId = eFfId;
    }

    // Decoder embedding (shares encoder input position, different column)
    const decEmbId = generateId();
    components.push({ id: decEmbId, type: 'embedding', name: 'Decoder_Embedding',
      position: { x: decX, y: encEmbId ? verticalSpacing : yPos },
      // T5/BART share one token-embedding matrix across encoder and decoder, so the
      // decoder copy is weight-tied (counted on the encoder embedding, not again here).
      params: { vocabSize: config.vocab_size || 32128, embeddingDim: encHiddenSize, maxSeqLen: config.max_position_embeddings || 512, tied: true },
      inputs: [], outputs: [] });
    let decLastId = decEmbId;

    // The decoder embedding takes the (shifted) target tokens — a source fed by
    // the same Input node as the encoder, NOT the encoder's output (that link is
    // cross-attention, added per layer below).
    connections.push({ id: generateConnId(), from: lastId, to: decEmbId, fromPort: 'bottom', toPort: 'top' });

    // Decoder layers: self-attention → cross-attention (attends to the encoder
    // output) → FFN, each with a residual add + norm. The cross-attention is the
    // seq2seq link; without it the decoder cannot see the encoder at all.
    const decLayerSpacing = 800;
    const decCompSpacing = 100;
    for (let i = 0; i < decNumLayers; i++) {
      const ly = verticalSpacing + i * decLayerSpacing;
      const dSelfAttnId = generateId();
      components.push({ id: dSelfAttnId, type: 'multiHeadAttention', name: `Dec_SelfAttn_${i + 1}`,
        position: { x: decX, y: ly },
        params: { numHeads, hiddenDim: encHiddenSize }, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from: decLastId, to: dSelfAttnId, fromPort: 'bottom', toPort: 'top' });

      const dAddId = generateId();
      components.push({ id: dAddId, type: 'add', name: `Dec_Add_${i + 1}`,
        position: { x: decX, y: ly + decCompSpacing }, params: {}, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from: decLastId, to: dAddId, fromPort: 'bottom', toPort: 'left' });
      connections.push({ id: generateConnId(), from: dSelfAttnId, to: dAddId, fromPort: 'bottom', toPort: 'right' });

      const dNorm1Id = generateId();
      components.push({ id: dNorm1Id, type: 'layerNorm', name: `Dec_Norm1_${i + 1}`,
        position: { x: decX, y: ly + decCompSpacing * 2 },
        params: { normalizedShape: encHiddenSize }, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from: dAddId, to: dNorm1Id, fromPort: 'bottom', toPort: 'top' });

      // Cross-attention: decoder queries attend to the encoder output (K/V).
      const dCrossId = generateId();
      components.push({ id: dCrossId, type: 'crossAttention', name: `Dec_CrossAttn_${i + 1}`,
        position: { x: decX, y: ly + decCompSpacing * 3 },
        params: { numHeads, hiddenDim: encHiddenSize, embedDim: encHiddenSize }, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from: dNorm1Id, to: dCrossId, fromPort: 'bottom', toPort: 'top' });
      connections.push({ id: generateConnId(), from: encLastId, to: dCrossId, fromPort: 'right', toPort: 'left' });

      const dAdd2Id = generateId();
      components.push({ id: dAdd2Id, type: 'add', name: `Dec_Add2_${i + 1}`,
        position: { x: decX, y: ly + decCompSpacing * 4 }, params: {}, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from: dNorm1Id, to: dAdd2Id, fromPort: 'bottom', toPort: 'left' });
      connections.push({ id: generateConnId(), from: dCrossId, to: dAdd2Id, fromPort: 'bottom', toPort: 'right' });

      const dNorm2Id = generateId();
      components.push({ id: dNorm2Id, type: 'layerNorm', name: `Dec_Norm2_${i + 1}`,
        position: { x: decX, y: ly + decCompSpacing * 5 },
        params: { normalizedShape: encHiddenSize }, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from: dAdd2Id, to: dNorm2Id, fromPort: 'bottom', toPort: 'top' });

      const dFfId = generateId();
      components.push({ id: dFfId, type: 'feedForward', name: `Dec_FFN_${i + 1}`,
        position: { x: decX, y: ly + decCompSpacing * 6 },
        params: { hiddenDim: encHiddenSize, ffDim }, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from: dNorm2Id, to: dFfId, fromPort: 'bottom', toPort: 'top' });

      decLastId = dFfId;
    }

    // Projection head
    const projId = generateId();
    const projY = verticalSpacing + decNumLayers * decLayerSpacing;
    // tie_word_embeddings (default true for T5/BART) shares the embedding matrix as
    // the output projection, so the LM head carries no separate weights. Only an
    // explicit `false` (rare for seq2seq) makes it a real matrix.
    const lmHeadTied = (config as any).tie_word_embeddings !== false;
    components.push({ id: projId, type: 'linear', name: 'LM_Head',
      position: { x: decX, y: projY },
      params: { inFeatures: encHiddenSize, outFeatures: config.vocab_size || 32128, ...(lmHeadTied ? { tied: true } : {}) },
      inputs: [], outputs: [] });
    connections.push({ id: generateConnId(), from: decLastId, to: projId, fromPort: 'bottom', toPort: 'top' });
    lastId = projId;
    yPos = projY + verticalSpacing;

  } else if (isEncoderDecoder && (typeLower.includes('whisper') || archLower.includes('whisper') || modelIdLower.includes('whisper'))) {
    // Whisper: audio encoder-decoder
    const dModel = (config as any).d_model || 512;
    const encLayers = (config as any).encoder_layers || 6;
    const numHeads = (config as any).encoder_attention_heads || 8;
    const ffDim = (config as any).encoder_ffn_dim || 2048;

    // Audio input (mel spectrogram)
    const melId = generateId();
    components.push({ id: melId, type: 'melSpectrogram', name: 'MelSpectrogram',
      position: { x: xPos, y: yPos }, params: {}, inputs: [], outputs: [] });
    connections.push({ id: generateConnId(), from: lastId, to: melId, fromPort: 'bottom', toPort: 'top' });
    lastId = melId; yPos += verticalSpacing;

    // Encoder conv stem (Whisper uses 2 Conv1d layers)
    const conv1Id = generateId();
    components.push({ id: conv1Id, type: 'conv1d', name: 'Enc_Conv1',
      position: { x: xPos, y: yPos },
      params: { outChannels: dModel, kernelSize: 3, stride: 1, padding: 1 }, inputs: [], outputs: [] });
    connections.push({ id: generateConnId(), from: lastId, to: conv1Id, fromPort: 'bottom', toPort: 'top' });
    lastId = conv1Id; yPos += verticalSpacing;

    const conv2Id = generateId();
    components.push({ id: conv2Id, type: 'conv1d', name: 'Enc_Conv2',
      position: { x: xPos, y: yPos },
      params: { outChannels: dModel, kernelSize: 3, stride: 2, padding: 1 }, inputs: [], outputs: [] });
    connections.push({ id: generateConnId(), from: lastId, to: conv2Id, fromPort: 'bottom', toPort: 'top' });
    lastId = conv2Id; yPos += verticalSpacing;

    // The conv stem emits [channels, time] and the encoder is token-major, so
    // without this the blocks read the time axis as the embedding width. It is
    // the permute Whisper's own forward pass does between the stem and the
    // encoder, and the same one the whisper-small template was missing.
    const encPermuteId = generateId();
    components.push({ id: encPermuteId, type: 'permute', name: 'Enc_ToTokens',
      position: { x: xPos, y: yPos }, params: { dims: [0, 2, 1] }, inputs: [], outputs: [] });
    connections.push({ id: generateConnId(), from: lastId, to: encPermuteId, fromPort: 'bottom', toPort: 'top' });
    lastId = encPermuteId; yPos += verticalSpacing;

    // Positional encoding
    const posEncId = generateId();
    components.push({ id: posEncId, type: 'positionalEncoding', name: 'Enc_PosEnc',
      position: { x: xPos, y: yPos },
      // maxLen is what the encoder actually positions: Whisper's 30-second
      // window is max_source_positions frames, 1500 for every released size.
      params: { dModel, embedDim: dModel, maxLen: (config as any).max_source_positions ?? 1500 },
      inputs: [], outputs: [] });
    connections.push({ id: generateConnId(), from: lastId, to: posEncId, fromPort: 'bottom', toPort: 'top' });
    lastId = posEncId; yPos += verticalSpacing;

    // Encoder transformer layers (simplified)
    const layerSpacing = 350;
    const compSpacing = 100;
    for (let i = 0; i < encLayers; i++) {
      const ly = yPos + i * layerSpacing;
      const attnId = generateId();
      components.push({ id: attnId, type: 'multiHeadAttention', name: `Enc_Attn_${i + 1}`,
        position: { x: xPos, y: ly },
        params: { numHeads, hiddenDim: dModel }, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from: lastId, to: attnId, fromPort: 'bottom', toPort: 'top' });

      const normId = generateId();
      components.push({ id: normId, type: 'layerNorm', name: `Enc_Norm_${i + 1}`,
        position: { x: xPos, y: ly + compSpacing },
        params: { normalizedShape: dModel }, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from: attnId, to: normId, fromPort: 'bottom', toPort: 'top' });

      const ffId = generateId();
      components.push({ id: ffId, type: 'feedForward', name: `Enc_FFN_${i + 1}`,
        position: { x: xPos, y: ly + compSpacing * 2 },
        params: { hiddenDim: dModel, ffDim }, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from: normId, to: ffId, fromPort: 'bottom', toPort: 'top' });
      lastId = ffId;
    }
    yPos += encLayers * layerSpacing + verticalSpacing;

    // The decoder, which was missing entirely. Whisper is a speech-to-TEXT
    // model and the import stopped at the audio encoder: no token embedding, no
    // decoder blocks, no LM head, which is 41% of the real parameter count and
    // a graph that cannot produce a transcript. The blocks cross-attend to the
    // encoder output the way the whisper-small template does.
    const encOutId = lastId;
    const decX = xPos + 520;
    const decLayers = (config as any).decoder_layers ?? encLayers;
    const decHeads = (config as any).decoder_attention_heads ?? numHeads;
    const decFfDim = (config as any).decoder_ffn_dim ?? ffDim;
    const maxTarget = (config as any).max_target_positions ?? 448;
    let decY = 50;

    const decInId = generateId();
    components.push({ id: decInId, type: 'input', name: 'decoder_tokens',
      position: { x: decX, y: decY }, params: { shape: [1, maxTarget] }, inputs: [], outputs: [] });
    decY += verticalSpacing;

    const decEmbId = generateId();
    components.push({ id: decEmbId, type: 'embedding', name: 'Dec_Token_Embedding',
      position: { x: decX, y: decY },
      params: { vocabSize: config.vocab_size || 51866, embeddingDim: dModel, maxSeqLen: maxTarget },
      inputs: [], outputs: [] });
    connections.push({ id: generateConnId(), from: decInId, to: decEmbId, fromPort: 'bottom', toPort: 'top' });
    decY += verticalSpacing;

    const decPosId = generateId();
    components.push({ id: decPosId, type: 'learnedPositionalEmbedding', name: 'Dec_PosEmbedding',
      position: { x: decX, y: decY },
      params: { maxLen: maxTarget, embedDim: dModel }, inputs: [], outputs: [] });
    connections.push({ id: generateConnId(), from: decEmbId, to: decPosId, fromPort: 'bottom', toPort: 'top' });
    decY += verticalSpacing;

    let decLastId = decPosId;
    for (let i = 0; i < decLayers; i++) {
      const ly = decY + i * layerSpacing;
      const selfId = generateId();
      components.push({ id: selfId, type: 'causalAttention', name: `Dec_SelfAttn_${i + 1}`,
        position: { x: decX, y: ly },
        params: { numHeads: decHeads, embedDim: dModel }, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from: decLastId, to: selfId, fromPort: 'bottom', toPort: 'top' });

      const crossId = generateId();
      components.push({ id: crossId, type: 'crossAttention', name: `Dec_CrossAttn_${i + 1}`,
        position: { x: decX, y: ly + compSpacing },
        params: { numHeads: decHeads, embedDim: dModel, kvDim: dModel }, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from: selfId, to: crossId, fromPort: 'bottom', toPort: 'top' });
      connections.push({ id: generateConnId(), from: encOutId, to: crossId, fromPort: 'bottom', toPort: 'left' });

      const dNormId = generateId();
      components.push({ id: dNormId, type: 'layerNorm', name: `Dec_Norm_${i + 1}`,
        position: { x: decX, y: ly + compSpacing * 2 },
        params: { normalizedShape: dModel }, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from: crossId, to: dNormId, fromPort: 'bottom', toPort: 'top' });

      const dFfId = generateId();
      components.push({ id: dFfId, type: 'feedForward', name: `Dec_FFN_${i + 1}`,
        position: { x: decX, y: ly + compSpacing * 3 },
        params: { hiddenDim: dModel, ffDim: decFfDim }, inputs: [], outputs: [] });
      connections.push({ id: generateConnId(), from: dNormId, to: dFfId, fromPort: 'bottom', toPort: 'top' });
      decLastId = dFfId;
    }
    decY += decLayers * layerSpacing;

    const decFinalNormId = generateId();
    components.push({ id: decFinalNormId, type: 'layerNorm', name: 'Dec_Norm_Final',
      position: { x: decX, y: decY }, params: { normalizedShape: dModel }, inputs: [], outputs: [] });
    connections.push({ id: generateConnId(), from: decLastId, to: decFinalNormId, fromPort: 'bottom', toPort: 'top' });
    decY += verticalSpacing;

    // Whisper ties the LM head to the token embedding, so the matrix is counted
    // once, on the embedding above.
    const lmHeadId = generateId();
    components.push({ id: lmHeadId, type: 'linear', name: 'LM_Head',
      position: { x: decX, y: decY },
      params: { inFeatures: dModel, outFeatures: config.vocab_size || 51866, tied: true },
      inputs: [], outputs: [] });
    connections.push({ id: generateConnId(), from: decFinalNormId, to: lmHeadId, fromPort: 'bottom', toPort: 'top' });
    lastId = lmHeadId;
    yPos = Math.max(yPos, decY + verticalSpacing);

  } else {
    // Unknown architecture — use any available transformer-like parameters
    const hiddenSizeAny: number = config.hidden_size ?? (config as any).d_model ?? (config as any).n_embd ?? 0;
    const numLayersAny: number  = config.num_hidden_layers ?? (config as any).n_layer ?? (config as any).num_layers ?? 0;
    const numHeadsAny: number   = config.num_attention_heads ?? (config as any).n_head ?? 0;
    console.warn(
      `[hfModelLoader] Unrecognised architecture for ${modelId}: model_type="${modelType}", architectures=${JSON.stringify(config.architectures ?? [])}. ` +
      `Falling back to generic transformer reconstruction (hidden_size=${hiddenSizeAny}, num_layers=${numLayersAny}). ` +
      `If both are 0 the loader will return only an Input node, caller should treat this as an import failure.`,
    );

    if (hiddenSizeAny > 0 && numLayersAny > 0) {
      const numLayers = numLayersAny;
      const hiddenSize = hiddenSizeAny;
      const numHeads = numHeadsAny || Math.max(1, Math.round(hiddenSize / 64));
      const intermediateSize = config.intermediate_size ?? (config as any).ffn_dim ?? hiddenSize * 4;
      
      // Add embedding layer if vocab_size exists (NLP model)
      if (config.vocab_size) {
        const embeddingId = generateId();
        components.push({
          id: embeddingId,
          type: 'embedding',
          name: 'Embedding',
          position: { x: xPos, y: yPos },
          params: {
            vocabSize: config.vocab_size,
            embeddingDim: hiddenSize,
            maxSeqLen: config.max_position_embeddings || 512,
          },
          inputs: [],
          outputs: [],
        });
        
        connections.push({
          id: generateConnId(),
          from: lastId,
          to: embeddingId,
          fromPort: 'bottom',
          toPort: 'top',
        });
        
        lastId = embeddingId;
        yPos += verticalSpacing;
      }
      
      // Add transformer blocks (generic structure)
      const layerSpacing = 500; // More space for generic transformer with more components
      const componentSpacing = 120;
      
      for (let i = 0; i < numLayers; i++) {
        const layerStartY = yPos;
        
        // Multi-head attention
        const attentionId = generateId();
        components.push({
          id: attentionId,
          type: 'multiHeadAttention',
          name: `Attention_${i + 1}`,
          position: { x: xPos - 150, y: layerStartY },
          params: {
            numHeads,
            hiddenDim: hiddenSize,
          },
          inputs: [],
          outputs: [],
        });
        
        connections.push({
          id: generateConnId(),
          from: lastId,
          to: attentionId,
          fromPort: 'bottom',
          toPort: 'top',
        });
        
        // Add residual connection
        const addId = generateId();
        components.push({
          id: addId,
          type: 'add',
          name: `Add_${i + 1}`,
          position: { x: xPos, y: layerStartY + componentSpacing },
          params: {},
          inputs: [],
          outputs: [],
        });
        
        connections.push({
          id: generateConnId(),
          from: lastId,
          to: addId,
          fromPort: 'bottom',
          toPort: 'left',
        });
        connections.push({
          id: generateConnId(),
          from: attentionId,
          to: addId,
          fromPort: 'bottom',
          toPort: 'right',
        });
        
        // LayerNorm
        const norm1Id = generateId();
        components.push({
          id: norm1Id,
          type: 'layerNorm',
          name: `LayerNorm_${i + 1}_1`,
          position: { x: xPos, y: layerStartY + componentSpacing * 2 },
          params: {
            normalizedShape: hiddenSize,
          },
          inputs: [],
          outputs: [],
        });
        
        connections.push({
          id: generateConnId(),
          from: addId,
          to: norm1Id,
          fromPort: 'bottom',
          toPort: 'top',
        });
        
        // Feed forward
        const ffId = generateId();
        components.push({
          id: ffId,
          type: 'feedForward',
          name: `FFN_${i + 1}`,
          position: { x: xPos, y: layerStartY + componentSpacing * 3 },
          params: {
            hiddenDim: hiddenSize,
            ffDim: intermediateSize,
          },
          inputs: [],
          outputs: [],
        });
        
        connections.push({
          id: generateConnId(),
          from: norm1Id,
          to: ffId,
          fromPort: 'bottom',
          toPort: 'top',
        });
        
        // Add residual connection after FFN
        const add2Id = generateId();
        components.push({
          id: add2Id,
          type: 'add',
          name: `Add_${i + 1}_2`,
          position: { x: xPos, y: layerStartY + componentSpacing * 4 },
          params: {},
          inputs: [],
          outputs: [],
        });
        
        connections.push({
          id: generateConnId(),
          from: norm1Id,
          to: add2Id,
          fromPort: 'bottom',
          toPort: 'left',
        });
        connections.push({
          id: generateConnId(),
          from: ffId,
          to: add2Id,
          fromPort: 'bottom',
          toPort: 'right',
        });
        
        // Final LayerNorm
        const norm2Id = generateId();
        components.push({
          id: norm2Id,
          type: 'layerNorm',
          name: `LayerNorm_${i + 1}_2`,
          position: { x: xPos, y: layerStartY + componentSpacing * 5 },
          params: {
            normalizedShape: hiddenSize,
          },
          inputs: [],
          outputs: [],
        });
        
        connections.push({
          id: generateConnId(),
          from: add2Id,
          to: norm2Id,
          fromPort: 'bottom',
          toPort: 'top',
        });
        
        lastId = norm2Id;
        yPos = layerStartY + layerSpacing; // Move to next layer with proper spacing
      }
    }
  }
  
  // Add Output component
  const outputId = generateId();
  components.push({
    id: outputId,
    type: 'output',
    name: 'Output',
    position: { x: xPos, y: yPos },
    params: {},
    inputs: [],
    outputs: [],
  });
  
  connections.push({
    id: generateConnId(),
    from: lastId,
    to: outputId,
    fromPort: 'bottom',
    toPort: 'top',
  });
  for (const extra of extraOutputs) {
    const id = generateId();
    const src = components.find(c => c.id === extra.from);
    components.push({
      id, type: 'output', name: extra.name,
      position: { x: src?.position.x ?? xPos, y: (src?.position.y ?? yPos) + verticalSpacing / 2 },
      params: {}, inputs: [], outputs: [],
    });
    connections.push({ id: generateConnId(), from: extra.from, to: id, fromPort: 'bottom', toPort: 'top' });
  }
  // Derive inputs/outputs once from connections (the source of truth)
  rebuildNodeIO(components, connections);

  // Tag each component with a dotted-path `scope` so ScopeFolderPanel can build a hierarchy.
  // Names in this loader follow conventions like `Attention_3`, `Enc_FFN_2`, `Stage1_Block2_Conv1`, etc.
  components.forEach((comp) => {
    const inferred = inferScopeFromHFName(comp.name);
    if (inferred) comp.scope = inferred;
  });

  return { components, connections };
}

/**
 * Map the synthetic layer names produced by this HF loader to nn.Module-style scope paths.
 * Returns undefined for inputs/outputs (which stay top-level).
 */
function inferScopeFromHFName(name: string): string | undefined {
  if (!name) return undefined;

  // Encoder/decoder transformer layers (T5, Whisper)
  let m = /^Enc_(Attn|Add|Norm)(?:_\d+)?_(\d+)$/.exec(name);
  if (m) return `encoder.layer.${parseInt(m[2], 10) - 1}.attention`;
  m = /^Enc_FFN_(\d+)$/.exec(name);
  if (m) return `encoder.layer.${parseInt(m[1], 10) - 1}.ffn`;

  m = /^Dec_(SelfAttn|CrossAttn|Add|Norm1)_(\d+)$/.exec(name);
  if (m) return `decoder.layer.${parseInt(m[2], 10) - 1}.attention`;
  m = /^Dec_FFN_(\d+)$/.exec(name);
  if (m) return `decoder.layer.${parseInt(m[1], 10) - 1}.ffn`;

  // BERT/GPT/ViT transformer layers — split into attention vs ffn for nicer folding
  m = /^(Attention|Mamba|DeltaNet|Add)_(\d+)$/.exec(name);
  if (m) return `layer.${parseInt(m[2], 10) - 1}.attention`;
  m = /^LayerNorm_(\d+)_1$/.exec(name);
  if (m) return `layer.${parseInt(m[1], 10) - 1}.attention`;
  m = /^Add_(\d+)_2$/.exec(name);
  if (m) return `layer.${parseInt(m[1], 10) - 1}.ffn`;
  m = /^LayerNorm_(\d+)_2$/.exec(name);
  if (m) return `layer.${parseInt(m[1], 10) - 1}.ffn`;
  m = /^FFN_(\d+)$/.exec(name);
  if (m) return `layer.${parseInt(m[1], 10) - 1}.ffn`;

  // ResNet stages: Stage1_Block2_Conv1 → stage.0.block.1
  m = /^Stage(\d+)_Block(\d+)_/.exec(name);
  if (m) return `stage.${parseInt(m[1], 10) - 1}.block.${parseInt(m[2], 10) - 1}`;

  // Stems
  if (/^Stem_/.test(name)) return 'stem';
  if (/^Enc_(Conv\d+|PosEnc)$/.test(name)) return 'encoder.stem';

  // Embeddings
  if (/^Encoder_Embedding$/.test(name)) return 'encoder.embeddings';
  if (/^Decoder_Embedding$/.test(name)) return 'decoder.embeddings';
  if (/^(Embedding|PatchEmbedding|MelSpectrogram)$/.test(name)) return 'embeddings';

  // Heads
  if (/^(LM_Head|Classifier|GlobalAvgPool|AdaptiveAvgPool|Flatten)$/.test(name)) return 'head';

  return undefined;
}

/**
 * Load and convert HF model to our format
 */
export async function loadHFModel(modelId: string): Promise<ModelArchitecture | null> {
  try {
    // The file's side, started before the config so the two round-trips overlap.
    // Fail-soft on purpose: no safetensors, a gated header, or a network miss
    // leaves `fileFacts` absent and the import proceeds on config alone, exactly
    // as it did before this existed.
    const headersP: Promise<HubHeaders | null> = fetchHubSafetensorsHeaders(modelId, { headers: hfAuthHeaders() }).catch(() => null);
    const config = await fetchHFModelConfig(modelId);
    if (!config) {
      throw new Error(`Failed to load config for model: ${modelId}`);
    }

    const { components, connections } = convertHFConfigToModel(modelId, config);
    const fileFacts = fileFactsFrom(await headersP, config.num_hidden_layers ?? null);

    return {
      id: `hf-${modelId}-${Date.now()}`,
      name: modelId.split('/').pop() || modelId,
      components,
      connections,
      fileFacts,
      // When config.json never loaded (gated / private / 404) the graph is built
      // from a generic family template, so the param count and shapes are NOT the
      // real model. Mark it so the StatsBar shows a persistent "≈ approximate"
      // badge, not just the transient load toast.
      approxParams: config._configSource === 'fallback',
      // Real total param count from HF safetensors metadata (available even for
      // gated models). Lets the badge show the true size next to the approximate
      // template structure. When the API did not carry it, the header we just
      // read is the same number, summed ourselves.
      realParamCount: (config as any)._realParamCount ?? fileFacts?.paramCount,
    };
  } catch (error) {
    console.error(`Error loading HF model ${modelId}:`, error);
    return null;
  }
}

/**
 * What the published weight files say, next to what config.json declared.
 * Pure shaping of an already-fetched header; `loadHFModel` is the caller and
 * the model-scan scripts do the same join offline.
 */
export function fileFactsFrom(h: HubHeaders | null, declaredLayers: number | null): ModelFileFacts | undefined {
  if (!h) return undefined;
  const f = inventoryFacts(buildTensorInventory(h.tensors));
  if (f.tensorCount === 0) return undefined;
  return {
    files: h.files.length,
    tensorCount: f.tensorCount,
    paramCount: f.paramCount,
    blockCount: f.blockCount,
    scopes: f.scopes,
    declaredLayers: typeof declaredLayers === 'number' && declaredLayers > 0 ? declaredLayers : null,
  };
}

/**
 * Load an HF model AND run the post-import structural verifier in one call.
 * Returns the model alongside the verifier verdict so callers can decide
 * whether to push to the store or surface a "this import looks broken" error.
 *
 * The verifier needs the source config to do the block-count check, so this
 * helper fetches it in parallel with the model build. Both requests hit the
 * same HF endpoints and dedupe via the browser HTTP cache.
 */
export async function loadAndVerifyHFModel(
  modelId: string,
): Promise<{
  model: ModelArchitecture | null;
  config: HFModelConfig | null;
  verdict: import('./architectureVerifier').VerifyResult;
}> {
  const { verifyImportedArchitecture } = await import('./architectureVerifier');
  const [model, config] = await Promise.all([
    loadHFModel(modelId),
    fetchHFModelConfig(modelId).catch(() => null),
  ]);
  const verdict = verifyImportedArchitecture(model, { kind: 'hf', modelId, config });

  // When the real config.json never loaded (gated / private / 404) we built a
  // generic family template, so the dimensions and param count are NOT the real
  // model. Tell the user once, here, so every importer surfaces it uniformly
  // instead of silently showing a confidently-wrong architecture.
  if (model && config?._configSource === 'fallback') {
    const family = config.model_type && config.model_type !== 'unknown'
      ? `generic ${config.model_type} template`
      : 'generic template';
    const realN = (config as any)._realParamCount as number | undefined;
    const realStr = typeof realN === 'number' && realN > 0
      ? ` HuggingFace reports the real model is ~${(realN / 1e9).toFixed(1)}B params.`
      : '';
    import('@/utils/toastStore')
      .then(({ toast }) => toast.warn(
        `Couldn't load the real config for "${modelId}" (it may be gated or private). ` +
        `Showing a ${family}: the layer sizes are approximate, not the actual model.${realStr} ` +
        `Add a HuggingFace token (and accept the model's license on HF) to load the real architecture.`,
        // One-click route to the token field instead of making users hunt for it.
        { label: 'Add HF token', onClick: () => window.dispatchEvent(new CustomEvent('byok:configure')) },
      ))
      .catch(() => { /* a missing toast must never break the import */ });
  }

  return { model, config, verdict };
}

