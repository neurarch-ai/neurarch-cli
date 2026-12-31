/**
 * The environment a serving launch runs with, read off the launch line
 * (`VLLM_USE_V1=0 vllm serve ...`, `env CUDA_VISIBLE_DEVICES=0,1 python -m
 * sglang.launch_server ...`) or from `export` / `ENV` lines before it.
 *
 * Engines read settings from the environment that change what serve-check
 * predicts, and some of them override a flag on the same line without a word:
 * vLLM's `VLLM_CPU_KVCACHE_SPACE` replaces `--kv-cache-memory-bytes`
 * (vllm-project/vllm#67033). So every engine variable gets one of three
 * answers, and none of them is silence:
 *
 *   modelled       the check applies it (CUDA_VISIBLE_DEVICES is the GPU
 *                  count the process sees; VLLM_ALLOW_LONG_MAX_MODEL_LEN lets
 *                  a launch past the derived context start);
 *   no-effect      the engine release in question ignores it;
 *   not-modelled   it changes something the check predicts and the check does
 *                  not model it. The report says what, and the gate counts the
 *                  launch as not fully read, so it can never be admitted on a
 *                  prediction made as if the variable were absent.
 *
 * Variables that are not engine settings (HF_TOKEN, NCCL_*, PATH) are not
 * listed. PURE.
 */
import type { ServeEngine } from './serveConfigCheck';

export interface LaunchEnvEffect {
  name: string;
  value: string;
  effect: 'modelled' | 'no-effect' | 'not-modelled';
  /** One sentence: what the variable does and what the check did with it. */
  what: string;
  source?: string;
}

const ASSIGN = /^([A-Za-z_][A-Za-z0-9_]*)=(.*)$/s;

/**
 * Leading environment assignments of one command, `env` and its `-i` / `-u NAME` / `--` options
 * included: `VLLM_USE_V1=0 vllm serve m` gives `{ VLLM_USE_V1: '0' }` and `['vllm', 'serve', 'm']`.
 */
export function splitEnvPrefix(tokens: string[]): { env: Record<string, string>; rest: string[] } {
  const env: Record<string, string> = {};
  let i = 0;
  for (;;) {
    const t = tokens[i];
    if (t == null) break;
    const m = ASSIGN.exec(t);
    if (m) { env[m[1]] = m[2]; i++; continue; }
    if (t === 'env' || t.endsWith('/env')) {
      i++;
      while (tokens[i] != null && /^-/.test(tokens[i])) {
        if (tokens[i] === '-u' || tokens[i] === '--unset') i += 2;
        else i++;
      }
      continue;
    }
    break;
  }
  return { env, rest: tokens.slice(i) };
}

const truthy = (v: string) => /^(1|true|yes|on)$/i.test(v.trim());
const before = (v: number[] | null, than: [number, number, number]): boolean | null => {
  if (!v) return null;
  for (let i = 0; i < 3; i++) if ((v[i] ?? 0) !== than[i]) return (v[i] ?? 0) < than[i];
  return false;
};

/** Engine variables that change nothing serve-check predicts: logging, ports, caches, telemetry, process plumbing. */
const VLLM_INERT = new Set([
  'VLLM_LOGGING_LEVEL', 'VLLM_CONFIGURE_LOGGING', 'VLLM_LOGGING_CONFIG_PATH', 'VLLM_LOGGING_PREFIX', 'VLLM_LOG_STATS_INTERVAL',
  'VLLM_HOST_IP', 'VLLM_PORT', 'VLLM_API_KEY', 'VLLM_NO_USAGE_STATS', 'VLLM_DO_NOT_TRACK', 'VLLM_USAGE_SOURCE',
  'VLLM_WORKER_MULTIPROC_METHOD', 'VLLM_ENABLE_V1_MULTIPROCESSING', 'VLLM_CACHE_ROOT', 'VLLM_CONFIG_ROOT', 'VLLM_ASSETS_CACHE',
  'VLLM_ENGINE_ITERATION_TIMEOUT_S', 'VLLM_RPC_TIMEOUT', 'VLLM_HTTP_TIMEOUT_KEEP_ALIVE', 'VLLM_KEEP_ALIVE_ON_ENGINE_DEATH',
  'VLLM_ENABLE_STARTUP_PLAN', 'VLLM_TRACE_FUNCTION', 'VLLM_SERVER_DEV_MODE', 'VLLM_DEBUG_LOG_API_SERVER_RESPONSE',
]);

/**
 * What each engine variable on a launch does to the prediction. `version` is the engine release the
 * check applies (null for llama.cpp); `versionGiven` says whether it was stated or assumed.
 */
export function launchEnvEffects(engine: ServeEngine, env: Record<string, string>, version: number[] | null, versionGiven: boolean, onGpu = true): LaunchEnvEffect[] {
  const out: LaunchEnvEffect[] = [];
  const add = (name: string, effect: LaunchEnvEffect['effect'], what: string, source?: string) => out.push({ name, value: env[name], effect, what, ...(source ? { source } : {}) });
  for (const name of Object.keys(env).sort()) {
    const value = env[name];
    const variable = /\$\{?[A-Za-z_]|\$\(|`/.test(value);
    if (name === 'CUDA_VISIBLE_DEVICES') {
      const ids = value.split(',').map((s) => s.trim()).filter(Boolean);
      if (variable || !ids.length) add(name, 'not-modelled', `CUDA_VISIBLE_DEVICES=${value} sets how many GPUs the engine sees, and its value is ${variable ? 'a shell variable' : 'empty'}; the GPU count was not taken from it.`);
      else add(name, 'modelled', `CUDA_VISIBLE_DEVICES lists ${ids.length} GPU${ids.length === 1 ? '' : 's'}: the check counts ${ids.length === 1 ? 'that one' : `those ${ids.length}`} as the GPUs the engine can use.`);
      continue;
    }
    if (name === 'HF_ENDPOINT') { add(name, 'not-modelled', `HF_ENDPOINT=${value} makes the engine download the model from a mirror; the files checked were read from huggingface.co, and the mirror's copy was not compared with them.`); continue; }
    if (engine === 'vllm') {
      if (name === 'VLLM_USE_V1') {
        if (truthy(value)) continue; // V1 is what the check models
        if (before(version, [0, 11, 0]) === false) { add(name, 'no-effect', `VLLM_USE_V1=${value} has no effect on vLLM 0.11.0 and later, which removed the V0 engine; the check models V1.`, 'https://github.com/vllm-project/vllm/releases/tag/v0.11.0'); continue; }
        add(name, 'not-modelled', `VLLM_USE_V1=${value} selects vLLM's V0 engine${versionGiven ? '' : ' on any release before 0.11.0 (this launch states no version)'}. The check models V1, and V0 sizes the KV cache and profiles memory differently (it has no separate pool for sliding-window layers), so the memory and KV capacity predictions were not made.`, 'https://github.com/vllm-project/vllm/releases/tag/v0.11.0');
        continue;
      }
      if (name === 'VLLM_ALLOW_LONG_MAX_MODEL_LEN') {
        if (truthy(value)) add(name, 'modelled', 'VLLM_ALLOW_LONG_MAX_MODEL_LEN lets vLLM start with --max-model-len past the derived maximum; a served length past it is a warning here, not a refusal, and positions past the trained length are extrapolated.');
        continue;
      }
      if (name === 'VLLM_CPU_KVCACHE_SPACE' && onGpu) { add(name, 'no-effect', 'VLLM_CPU_KVCACHE_SPACE is read on a CPU host only (vllm/platforms/cpu.py); this launch is checked on a GPU.', 'https://github.com/vllm-project/vllm/issues/67033'); continue; }
      if (name === 'VLLM_CPU_KVCACHE_SPACE') { add(name, 'not-modelled', `VLLM_CPU_KVCACHE_SPACE=${value} sets the KV cache size in GiB on a CPU host and silently replaces --kv-cache-memory-bytes (any non-empty value, 0 included). The check models GPU memory only.`, 'https://github.com/vllm-project/vllm/issues/67033'); continue; }
      if (name === 'VLLM_ATTENTION_BACKEND') { add(name, 'not-modelled', `VLLM_ATTENTION_BACKEND=${value} picks the attention kernel, which decides the block sizes and KV cache dtypes the engine accepts; the check assumes the default backend.`); continue; }
      if (name === 'VLLM_USE_MODELSCOPE') { if (truthy(value)) add(name, 'not-modelled', 'VLLM_USE_MODELSCOPE makes vLLM download the model from ModelScope; the files checked were read from huggingface.co, and the ModelScope copy was not compared with them.'); continue; }
      if (VLLM_INERT.has(name)) continue;
      if (/^VLLM_/.test(name)) add(name, 'not-modelled', `${name}=${value} is a vLLM setting the check does not read; whether it changes memory, the parallel layout or the served length was not checked.`);
      continue;
    }
    if (engine === 'sglang') {
      if (name === 'SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN') {
        if (truthy(value)) add(name, 'modelled', 'SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN lets SGLang start with --context-length past the derived maximum; a served length past it is a warning here, not a refusal.');
        continue;
      }
      if (/^(SGLANG|SGL)_/.test(name)) add(name, 'not-modelled', `${name}=${value} is an SGLang setting the check does not read; whether it changes memory, the parallel layout or the served length was not checked.`);
      continue;
    }
    // llama-server reads every flag from LLAMA_ARG_<FLAG> as well (tools/server/README.md); a flag set that way is not on the command line the check parsed.
    if (engine === 'llamacpp' && /^LLAMA_ARG_/.test(name)) add(name, 'not-modelled', `${name}=${value} sets a llama-server flag through the environment; the check reads the command line only, so that flag was not checked.`);
  }
  return out;
}

/** GPUs the environment makes visible, when CUDA_VISIBLE_DEVICES was modelled. */
export function visibleGpus(effects: LaunchEnvEffect[]): number | undefined {
  const e = effects.find((x) => x.name === 'CUDA_VISIBLE_DEVICES' && x.effect === 'modelled');
  return e ? e.value.split(',').map((s) => s.trim()).filter(Boolean).length : undefined;
}
