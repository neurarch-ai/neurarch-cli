/**
 * Will this LoRA adapter take effect on this base? Decided from tensor names
 * alone, which are in the safetensors header, so no weights are downloaded and
 * nothing is run.
 *
 * The failure it exists for is documented in vllm-project/vllm#34186 and
 * #48019: an adapter trained through a text-only class names its modules
 * `model.layers.0...`; the base checkpoint keeps its language model under
 * `language_model`; the engine validated only the last path component, stored
 * the adapter under keys nothing asks for, and served base-model output with
 * no error. vLLM applied nothing for that class through v0.32.0 and fixed it in
 * v0.33.0 (#62224, merged 2026-10-19).
 *
 * What this can say: the adapter's module paths do or do not exist in the base
 * checkpoint, and how they differ. What it cannot say: what a given engine
 * build does with them, beyond the one case above that the engine's own issue
 * tracker records.
 */
import type { ScanFinding } from './modelScan';

const LORA_SUFFIX = /\.(lora_A|lora_B|lora_embedding_A|lora_embedding_B|lora_magnitude_vector)(\.[\w-]+)?(\.weight)?$/;
/** Path segments every checkpoint layout adds or drops freely (transformers' base-model prefix). */
const GENERIC = new Set(['model', 'base_model']);

/** Module paths an adapter's tensors target: `base_model.model.` and the LoRA suffix removed. */
export function loraModulePaths(tensorNames: Iterable<string>): string[] {
  const out = new Set<string>();
  for (const n of tensorNames) {
    const m = LORA_SUFFIX.exec(n);
    if (!m) continue;
    out.add(n.slice(0, m.index).replace(/^base_model\.model\./, ''));
  }
  return [...out].sort();
}

export interface AdapterLayout {
  /** Distinct modules the adapter targets. */
  modules: number;
  /** The same path exists in the base checkpoint. */
  exact: number;
  /** The same segments in another order (`model.language_model` against `language_model.model`): a known layout change, not a mismatch. */
  sameLayout: number;
  /** The base keeps the module under a wrapper the adapter does not name, keyed by the wrapper. */
  missingWrapper: Record<string, number>;
  /** The adapter names a wrapper the base checkpoint does not have. */
  extraWrapper: Record<string, number>;
  /** No module of the base ends the way this path does. */
  noMatch: number;
  /** The adapter targets `lm_head` and the checkpoint stores none, because the head is tied to the embeddings. Not a mismatch, and not counted in the verdict. */
  tiedHead: number;
  verdict: 'match' | 'missing-wrapper' | 'extra-wrapper' | 'no-match' | 'mixed';
  /** For `missing-wrapper` and `extra-wrapper`: the wrapper most modules differ by. */
  wrapper?: string;
}

const inc = (o: Record<string, number>, k: string) => { o[k] = (o[k] ?? 0) + 1; };
const top = (o: Record<string, number>) => Object.entries(o).sort((a, b) => b[1] - a[1])[0]?.[0];
const sum = (o: Record<string, number>) => Object.values(o).reduce((a, b) => a + b, 0);

/**
 * Compare an adapter's target modules with the base checkpoint's modules.
 * Returns null when either side has nothing to compare (an adapter with no LoRA
 * tensors, a base whose tensor names could not be read).
 */
export function adapterLayout(adapterTensors: Iterable<string>, baseTensors: Iterable<string>): AdapterLayout | null {
  const paths = loraModulePaths(adapterTensors);
  const mods = new Set<string>();
  for (const n of baseTensors) mods.add(n.replace(/\.(weight|bias)$/, ''));
  if (!paths.length || !mods.size) return null;
  // Every tail of every base module, so a path can be found under another prefix.
  const tails = new Map<string, string>();
  for (const m of mods) {
    const parts = m.split('.');
    for (let i = 0; i < parts.length; i++) {
      const t = parts.slice(i).join('.');
      if (!tails.has(t)) tails.set(t, m);
    }
  }
  const r: AdapterLayout = { modules: paths.length, exact: 0, sameLayout: 0, missingWrapper: {}, extraWrapper: {}, noMatch: 0, tiedHead: 0, verdict: 'mixed' };
  const storesHead = [...mods].some((m) => m === 'lm_head' || m.endsWith('.lm_head'));
  for (const p of paths) {
    if (mods.has(p)) { r.exact++; continue; }
    if (!storesHead && (p === 'lm_head' || p.endsWith('.lm_head'))) { r.tiedHead++; continue; }
    const parts = p.split('.');
    let at = -1;
    let base = '';
    // A shared tail of three segments or more (`self_attn.q_proj` alone is in every layer of every model).
    for (let i = 0; i < parts.length && parts.length - i >= 3; i++) {
      const hit = tails.get(parts.slice(i).join('.'));
      if (hit) { at = i; base = hit; break; }
    }
    if (at < 0) { r.noMatch++; continue; }
    const bparts = base.split('.');
    const pa = parts.slice(0, at).filter((s) => !GENERIC.has(s));
    const pb = bparts.slice(0, bparts.length - (parts.length - at)).filter((s) => !GENERIC.has(s));
    const sa = new Set(pa);
    const sb = new Set(pb);
    if ([...pa].sort().join('.') === [...pb].sort().join('.')) r.sameLayout++;
    else if (pa.every((s) => sb.has(s))) inc(r.missingWrapper, [...sb].filter((s) => !sa.has(s)).sort().join('.'));
    else if (pb.every((s) => sa.has(s))) inc(r.extraWrapper, [...sa].filter((s) => !sb.has(s)).sort().join('.'));
    else r.noMatch++;
  }
  const missing = sum(r.missingWrapper);
  const extra = sum(r.extraWrapper);
  const n = r.modules - r.tiedHead;
  if (r.exact + r.sameLayout === n) r.verdict = 'match';
  else if (r.noMatch === n) r.verdict = 'no-match';
  else if (missing >= n * 0.9) { r.verdict = 'missing-wrapper'; r.wrapper = top(r.missingWrapper); }
  else if (extra >= n * 0.9) { r.verdict = 'extra-wrapper'; r.wrapper = top(r.extraWrapper); }
  return r;
}

export interface ServingEngine { name: 'vllm' | 'sglang'; version?: string }

/** `0.32.0` before `0.33.0`. Unparseable versions compare as unknown (undefined). */
export function versionBefore(version: string | undefined, than: [number, number, number]): boolean | undefined {
  const m = version ? /^v?(\d+)\.(\d+)(?:\.(\d+))?/.exec(version) : null;
  if (!m) return undefined;
  const v = [Number(m[1]), Number(m[2]), Number(m[3] ?? 0)];
  for (let i = 0; i < 3; i++) if (v[i] !== than[i]) return v[i] < than[i];
  return false;
}

/** The first vLLM release that applies a text-only adapter to the language model of a multimodal wrapper (vllm-project/vllm#62224). */
export const VLLM_WRAPPER_FIX: [number, number, number] = [0, 33, 0];

/** The first vLLM release that applies rsLoRA's alpha / sqrt(r) scaling (vllm-project/vllm#6909, merged 2024-12-31, first in v0.7.0). Before it the adapter loads and is scaled by alpha / r. */
export const VLLM_RSLORA_SINCE: [number, number, number] = [0, 7, 0];
const VLLM_RSLORA_PR = 'https://github.com/vllm-project/vllm/pull/6909';
/** vLLM rejects DoRA at load: vllm/lora/peft_helper.py `if self.use_dora: error_msg.append("vLLM does not yet support DoRA.")`, from the PEFTHelper (v0.6.5, #11003) to main (6d779a4ff1, 2026-11-29). */
const VLLM_DORA_SRC = 'https://github.com/vllm-project/vllm/blob/6d779a4ff1f8d1e5dd4c7990bb8c314f40b9cba5/vllm/lora/peft_helper.py';
/** SGLang scales every adapter by lora_alpha / r (python/sglang/srt/lora/lora.py) and refuses DoRA (lora_manager.py), at main db88d15323, 2026-11-29. */
const SGLANG_LORA_SRC = 'https://github.com/sgl-project/sglang/blob/db88d15323728480c2bc1c7bc4fbd55609fcfec6/python/sglang/srt/lora/lora.py';
const SGLANG_DORA_SRC = 'https://github.com/sgl-project/sglang/blob/db88d15323728480c2bc1c7bc4fbd55609fcfec6/python/sglang/srt/lora/lora_manager.py';

export interface AdapterInput {
  adapter: string;
  base: string;
  layout: AdapterLayout | null;
  /** The engine the deployment file launches, with its version when the file states one. */
  engine?: ServingEngine;
  /** The base named in the adapter's own adapter_config.json, when the launch line serves it on another id. */
  recordedBase?: string;
  /** Whether adapter_config.json carries a commit for the base (`revision`). Undefined when the config was not read. */
  baseCommitRecorded?: boolean;
  /** adapter_config.json `use_rslora` / `use_dora`. Undefined when the config was not read. */
  rslora?: boolean;
  dora?: boolean;
}

/**
 * rsLoRA and DoRA against the engine that serves the adapter. PEFT applies both; the engines do not
 * always: vLLM before 0.7.0 scaled an rsLoRA adapter by alpha / r instead of alpha / sqrt(r) with no
 * error (vllm-project/vllm#10798), SGLang still does, and neither engine loads a DoRA adapter.
 */
export function adapterScalingFindings(a: AdapterInput): ScanFinding[] {
  const out: ScanFinding[] = [];
  const e = a.engine;
  if (!e) return out; // loaded through PEFT, which applies both
  const where = e.version ? `${e.name === 'vllm' ? 'vLLM' : 'SGLang'} ${e.version}` : e.name === 'vllm' ? 'vLLM' : 'SGLang';
  if (a.dora) {
    out.push(e.name === 'vllm'
      ? { lane: 'behavior', severity: 'high', kind: 'adapter-dora', message: `adapter_config.json sets use_dora: vLLM does not support DoRA and refuses the adapter at load ("vLLM does not yet support DoRA.", from 0.6.5 through main on 2026-11-29).`, fix: 'Merge the DoRA adapter into the base and serve the merged weights, or serve it through PEFT.', url: VLLM_DORA_SRC }
      : { lane: 'behavior', severity: 'high', kind: 'adapter-dora', message: `adapter_config.json sets use_dora: SGLang refuses DoRA adapters at load ("LoRA serving currently doesn't support DoRA adapters", main on 2026-11-29).`, fix: 'Merge the DoRA adapter into the base and serve the merged weights, or serve it through PEFT.', url: SGLANG_DORA_SRC });
  }
  if (a.rslora) {
    const what = 'adapter_config.json sets use_rslora, so PEFT scales the update by lora_alpha / sqrt(r); an engine that ignores it scales by lora_alpha / r and serves different output with no error';
    if (e.name === 'sglang') out.push({ lane: 'behavior', severity: 'high', kind: 'adapter-rslora', message: `${what}. ${where} scales every adapter by lora_alpha / r (main on 2026-11-29 does not read use_rslora).`, fix: 'Merge the adapter into the base before serving, or re-export it with use_rslora false and lora_alpha multiplied by sqrt(r), which gives the same update under alpha / r scaling.', url: SGLANG_LORA_SRC });
    else {
      const old = versionBefore(e.version, VLLM_RSLORA_SINCE);
      if (old === true) out.push({ lane: 'behavior', severity: 'high', kind: 'adapter-rslora', message: `${what}. ${where} ignores use_rslora: rsLoRA scaling is applied from vLLM 0.7.0.`, fix: 'Serve on vLLM 0.7.0 or later, or merge the adapter into the base before serving.', url: VLLM_RSLORA_PR });
      else if (old === undefined) out.push({ lane: 'behavior', severity: 'medium', kind: 'adapter-rslora', message: `${what}. vLLM applies rsLoRA from 0.7.0 and ignores it before; the engine version is not in this file.`, fix: 'State the vLLM version (a pinned image or vllm==), and serve on 0.7.0 or later.', url: VLLM_RSLORA_PR });
    }
  }
  return out;
}

/** Findings for one adapter on one base. Behavior lane: these are about what gets served, not about an attacker. */
export function assessAdapter(a: AdapterInput): ScanFinding[] {
  const out: ScanFinding[] = [];
  const l = a.layout;
  if (l?.verdict === 'missing-wrapper' && l.wrapper === 'language_model') {
    const before = a.engine?.name === 'vllm' ? versionBefore(a.engine.version, VLLM_WRAPPER_FIX) : undefined;
    const where = a.engine?.name === 'vllm' && a.engine.version ? `vLLM ${a.engine.version}` : 'vLLM';
    const what = `${l.modules} of this adapter's modules are named without the language_model level that ${a.base} keeps them under (usually because it was trained through a text-only class).`;
    if (before === true) out.push({ lane: 'behavior', severity: 'high', kind: 'adapter-noop-wrapper', message: `${what} ${where} loads it without an error and applies none of it: the output is the base model's. Fixed in vLLM 0.33.0.`, fix: 'Serve on vLLM 0.33.0 or later, or merge the adapter into the base before serving.', url: 'https://github.com/vllm-project/vllm/issues/34186' });
    else if (before === false) out.push({ lane: 'behavior', severity: 'low', kind: 'adapter-wrapper-layout', message: `${what} ${where} applies it (fixed in 0.33.0); earlier versions loaded it and applied none of it.`, url: 'https://github.com/vllm-project/vllm/issues/34186' });
    else out.push({ lane: 'behavior', severity: 'medium', kind: 'adapter-noop-wrapper', message: `${what} vLLM 0.32.0 and earlier load such an adapter without an error and apply none of it; 0.33.0 and later apply it. The engine version is not in this file.`, fix: 'Check the vLLM version this is served on, and compare one output with and without the adapter before go-live.', url: 'https://github.com/vllm-project/vllm/issues/34186' });
  } else if (l?.verdict === 'missing-wrapper') {
    out.push({ lane: 'behavior', severity: 'low', kind: 'adapter-wrapper-layout', message: `${l.modules} of this adapter's modules are named without the ${l.wrapper} level that ${a.base} keeps them under. PEFT resolves that through the class it was trained with; a serving engine that matches full paths may apply none of it.`, fix: 'Compare one output with and without the adapter on the engine you serve with.' });
  } else if (l?.verdict === 'no-match') {
    out.push({ lane: 'behavior', severity: 'high', kind: 'adapter-no-match', message: `None of this adapter's ${l.modules} target modules exists in ${a.base}. It was trained for a different model, or the base named here is the wrong one.` });
  } else if (l && l.noMatch > 0 && l.verdict !== 'match') {
    out.push({ lane: 'behavior', severity: 'medium', kind: 'adapter-partial-match', message: `${l.noMatch} of this adapter's ${l.modules} target modules ${l.noMatch === 1 ? 'does' : 'do'} not exist in ${a.base}.` });
  }
  if (a.recordedBase && a.recordedBase.toLowerCase() !== a.base.toLowerCase()) {
    out.push({ lane: 'behavior', severity: 'medium', kind: 'adapter-base-differs', message: `adapter_config.json says this adapter was trained on ${a.recordedBase}; this file serves it on ${a.base}.`, fix: 'Confirm the two are the same weights (a quantized or renamed copy is fine; a different fine-tune is not).' });
  }
  out.push(...adapterScalingFindings(a));
  if (a.baseCommitRecorded === false) {
    out.push({ lane: 'hygiene', severity: 'low', kind: 'adapter-base-unpinned', message: `The adapter's config names its base (${a.recordedBase ?? a.base}) without a commit, so nothing records which revision it was trained against.`, fix: 'Add "revision": "<base commit>" to adapter_config.json when you export the adapter.' });
  }
  return out;
}
