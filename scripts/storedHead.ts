/**
 * storedHead — does this checkpoint store its tied embedding matrix twice?
 *
 * A model with `tie_word_embeddings` has ONE vocab x hidden matrix: the input
 * embedding and the output head are the same tensor. Our reconstruction counts
 * it once, because there is one. Some published checkpoints nevertheless write
 * it to disk twice, under `model.embed_tokens.weight` AND `lm_head.weight`, and
 * `safetensors.total` counts every scalar in the file. Qwen3-0.6B is the case
 * that found it: the reconstruction came back 20.7% below the file, and the gap
 * is exactly 151936 x 1024.
 *
 * The rule is decided by what the file CONTAINS, never by the size of the miss:
 * the extra is added only when the config says the head is tied AND the
 * safetensors header lists a head tensor and an input-embedding tensor of the
 * same shape. Qwen3-4B, Qwen2.5-0.5B and Llama-3.2-1B are tied too and store the
 * matrix once; their headers carry no `lm_head.weight`, so they are untouched.
 * Reading the miss and subtracting vocab x hidden wherever it happened to fit
 * would be selection on the delta, the thing `model-pages.ts` refuses.
 *
 * `storedTwice` is pure. The header readers below take an injectable fetch, so
 * `/m/` (via the committed `public/models/_stored-heads.json`, written by
 * `npm run fetch:stored-heads`) and `npx neurarch` (live) run the same rule.
 */

export interface TensorInfo {
  name: string;
  shape: number[];
}

/** One duplicated matrix, with the names it was found under. */
export interface StoredTwice {
  /** Scalars the file stores beyond the model's own parameters. */
  extra: number;
  head: string;
  embedding: string;
  shape: number[];
}

/**
 * `tie_word_embeddings` when a config omits the key: the default of that model
 * type's config class in `transformers` (`PretrainedConfig` itself defaults to
 * true). Only types whose class overrides it to false are listed, and each was
 * read from `src/transformers/models/<type>/configuration_<type>.py` on main
 * on 2026-10-17 (`tie_word_embeddings: bool = False`). A type not listed falls
 * back to true, which can only ADD an extra when the file also stores both
 * tensors at one shape.
 */
export const TIE_DEFAULT_FALSE: ReadonlySet<string> = new Set([
  'llama', 'mistral', 'mixtral', 'qwen2', 'qwen2_moe', 'qwen3', 'qwen3_moe',
  'phi', 'phi3', 'olmo', 'olmo2', 'granite', 'stablelm', 'deepseek_v3', 'gpt_neox',
]);

/** Sub-configs that hold the language model, at any depth up to three. */
const LM_SUBCONFIG = /^(text|llm|language|language_model|thinker|decoder)_config$/;

function lmSubConfigs(config: Record<string, any>, depth = 0): Record<string, any>[] {
  if (depth > 3 || !config || typeof config !== 'object') return [];
  const out: Record<string, any>[] = [];
  for (const [k, v] of Object.entries(config)) {
    if (!v || typeof v !== 'object' || Array.isArray(v)) continue;
    if (LM_SUBCONFIG.test(k)) out.push(v);
    out.push(...lmSubConfigs(v, depth + 1));
  }
  return out;
}

/**
 * Whether the model's output head IS its input embedding. The top-level key
 * wins; otherwise the language sub-configs decide (InternVL2 declares
 * `llm_config.tie_word_embeddings: false` and stores two distinct matrices),
 * and any `false` among them means untied, because a false "tied" is the only
 * way this rule can add scalars that are really parameters. With no key
 * anywhere, the config class default of any model type present decides.
 */
export function isTied(config: Record<string, any>): boolean {
  if (typeof config.tie_word_embeddings === 'boolean') return config.tie_word_embeddings;
  const subs = lmSubConfigs(config);
  const nested = subs.map((s) => s.tie_word_embeddings).filter((v): v is boolean => typeof v === 'boolean');
  if (nested.length) return nested.every(Boolean);
  const types = [config, ...subs].map((c) => String(c.model_type ?? ''));
  return !types.some((t) => TIE_DEFAULT_FALSE.has(t));
}

/** Output-head tensor names, by suffix. */
const HEAD = /(^|\.)(lm_head|embed_out)\.weight$/;
/** Input-embedding tensor names, by suffix. */
const EMBED = /(^|\.)(embed_tokens|wte|word_embeddings|tok_embeddings|embed_in)\.weight$/;

export function isCandidate(name: string): boolean {
  return HEAD.test(name) || EMBED.test(name);
}

export function storedTwice(config: Record<string, any>, tensors: TensorInfo[]): StoredTwice | null {
  if (!isTied(config)) return null;
  const heads = tensors.filter((t) => HEAD.test(t.name));
  const embeds = tensors.filter((t) => EMBED.test(t.name));
  for (const h of heads) {
    const e = embeds.find((x) => x.shape.length === h.shape.length && x.shape.every((d, i) => d === h.shape[i]));
    if (e) {
      return { extra: h.shape.reduce((a, b) => a * b, 1), head: h.name, embedding: e.name, shape: [...h.shape] };
    }
  }
  return null;
}

// ── Reading a header without downloading the weights ─────────────────────────

const HF = 'https://huggingface.co';

function authHeaders(): Record<string, string> {
  const token = typeof process !== 'undefined' ? process.env?.HF_TOKEN?.trim() : undefined;
  return token ? { Authorization: `Bearer ${token}` } : {};
}

/** The tensor table of one safetensors file: an 8-byte length, then that much JSON. */
export async function readSafetensorsHeader(url: string, fetchImpl: typeof fetch = fetch): Promise<TensorInfo[] | null> {
  try {
    const r1 = await fetchImpl(url, { headers: { ...authHeaders(), Range: 'bytes=0-7' } });
    if (!r1.ok) return null;
    const lenBuf = new Uint8Array(await r1.arrayBuffer()).slice(0, 8);
    if (lenBuf.length < 8) return null;
    const n = Number(new DataView(lenBuf.buffer).getBigUint64(0, true));
    if (!(n > 0 && n < 100_000_000)) return null;
    const r2 = await fetchImpl(url, { headers: { ...authHeaders(), Range: `bytes=8-${8 + n - 1}` } });
    if (!r2.ok) return null;
    const header = JSON.parse(new TextDecoder().decode(await r2.arrayBuffer())) as Record<string, any>;
    return Object.entries(header)
      .filter(([k]) => k !== '__metadata__')
      .map(([name, v]) => ({ name, shape: (v?.shape ?? []) as number[] }));
  } catch {
    return null;
  }
}

/** What one read of a repo found, in the form `_stored-heads.json` commits. */
export interface StoredHeadRow {
  modelId: string;
  /** The commit the files were read at. */
  revision: string;
  /** The files whose headers were read. */
  files: string[];
  /** Head and input-embedding tensors in those headers, with shapes. The
   *  verdict is not stored beside them: `storedTwice` is applied at build
   *  time, so a change to the rule cannot leave a stale verdict committed. */
  tensors: TensorInfo[];
  source: string;
  fetchedAt: string;
}

/**
 * Read the candidate tensors of a repo at `main`. A sharded checkpoint is read
 * through `model.safetensors.index.json`, and only the shards holding a head
 * or embedding tensor have their headers fetched.
 */
export async function readStoredHead(
  modelId: string,
  fetchImpl: typeof fetch = fetch,
): Promise<StoredHeadRow | { error: string }> {
  let info: any;
  try {
    const r = await fetchImpl(`${HF}/api/models/${modelId}`, { headers: authHeaders() });
    if (!r.ok) return { error: `Hub API answered ${r.status}` };
    info = await r.json();
  } catch (e) {
    return { error: `Hub API unreachable (${(e as Error).message})` };
  }
  const revision = String(info?.sha ?? 'main');
  const names: string[] = (info?.siblings ?? []).map((s: any) => String(s.rfilename));
  const base = `${HF}/${modelId}/resolve/${revision}`;
  let files: string[];
  if (names.includes('model.safetensors.index.json')) {
    try {
      const r = await fetchImpl(`${base}/model.safetensors.index.json`, { headers: authHeaders() });
      if (!r.ok) return { error: `index answered ${r.status}` };
      const idx = (await r.json()) as { weight_map?: Record<string, string> };
      files = [...new Set(Object.entries(idx.weight_map ?? {}).filter(([k]) => isCandidate(k)).map(([, f]) => f))];
    } catch (e) {
      return { error: `index unreadable (${(e as Error).message})` };
    }
  } else {
    files = names.filter((n) => n.endsWith('.safetensors') && !n.includes('/'));
  }
  if (!files.length) return { error: 'no root-level safetensors file' };
  const tensors: TensorInfo[] = [];
  for (const f of files.sort()) {
    const t = await readSafetensorsHeader(`${base}/${f}`, fetchImpl);
    if (!t) return { error: `header of ${f} unreadable` };
    tensors.push(...t.filter((x) => isCandidate(x.name)));
  }
  tensors.sort((a, b) => a.name.localeCompare(b.name));
  return {
    modelId, revision, files: files.sort(), tensors,
    source: `${HF}/${modelId}/tree/${revision}`,
    fetchedAt: new Date().toISOString().slice(0, 10),
  };
}
