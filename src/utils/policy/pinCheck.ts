/**
 * `neurarch pin-check`: Hugging Face downloads that are not pinned to a commit.
 *
 * A model id without a revision resolves to whatever `main` points at on the
 * day the job runs. The weights, the tokenizer, the chat template and the
 * config can all move under the same name, so two runs of one script can load
 * two different models, and nothing in the repository records which. Pinning
 * the commit sha makes the download reproducible and makes a change visible:
 * it arrives as a diff that moves the sha (the Renovate preset at
 * /changes-feeds/ opens that diff, with what changed key by key).
 *
 * Aligned with Bandit B615 (huggingface_unsafe_download). The decisions below
 * that come from Bandit's plugin, bandit/plugins/huggingface_unsafe_download.py
 * at commit 68ebe11ef79263be27ec223184b94a4fc394a622 (Apache-2.0, Copyright
 * the Bandit authors / PyCQA, see NOTICE), are:
 *   - the calls: from_pretrained, load_dataset, hf_hub_download, snapshot_download;
 *   - a revision is pinned when `revision=` or `commit_id=` is a literal of at
 *     least 7 hexadecimal characters, and anything else literal ("main",
 *     "v1.0.0", "refs/pr/1") is floating;
 *   - a revision given as an expression (a variable, a subscript, a call) is
 *     given the benefit of the doubt, because its value is not in the file;
 *   - a first argument starting with "./", "/" or "../" is a local path.
 * On Bandit's own examples this scanner flags the same 15 lines Bandit 1.9.4
 * flags (pinCheck.test.ts).
 *
 * Where it differs from Bandit, and why:
 *   - It also reads `pipeline(model=...)`, `vllm serve`, the vLLM and SGLang
 *     server modules, `huggingface-cli download` / `hf download`, and YAML
 *     model keys, because a serving launch or a training recipe pulls weights
 *     exactly like a Python call does.
 *   - A repo id held in a variable is its own rule (`pin/hf-unpinned-dynamic`)
 *     at info, not a warning: Bandit flags `from_pretrained(model_path)`, and
 *     in real repositories that variable is a local checkpoint about as often
 *     as it is a Hub id. The finding stays visible; it does not nag.
 *   - `**kwargs` in the call and `local_files_only=True` are treated like a
 *     variable revision (the file does not say what is downloaded).
 *   - A literal with two or more slashes is a local path: a Hub id has one.
 *   - `# nosec` and `# nosec B615` on the call are honoured, as Bandit does,
 *     so a repository that already triaged B615 does not triage twice.
 *
 * Pure: text in, hits out. The CLI reads the files and, only when asked
 * (`--resolve`), the current commit from the Hub API.
 */
import type { Finding, Severity } from './types';

export const RENOVATE_PRESET_URL = 'https://www.neurarch.com/changes-feeds/renovate/preset.json';
export const CHANGE_FEEDS_URL = 'https://www.neurarch.com/changes-feeds/';

export type PinRule = 'pin/hf-unpinned' | 'pin/hf-floating-revision' | 'pin/hf-unpinned-dynamic';

/** Stable short codes, for people who file tickets by number, and the Bandit id each one aligns with. */
export const PIN_RULE_META: Record<PinRule, { code: string; severity: Severity; bandit: string; summary: string }> = {
  'pin/hf-unpinned': { code: 'NX-PIN-001', severity: 'warn', bandit: 'B615', summary: 'A Hugging Face download names a repo and no revision, so it loads whatever main is on the day it runs.' },
  'pin/hf-floating-revision': { code: 'NX-PIN-002', severity: 'warn', bandit: 'B615', summary: 'A Hugging Face download names a branch or tag (main, v1.0, refs/pr/1), which can be moved, instead of a commit.' },
  'pin/hf-unpinned-dynamic': { code: 'NX-PIN-003', severity: 'info', bandit: 'B615', summary: 'A Hugging Face download takes its repo id from a variable and has no revision; if the value is a Hub id, it is not pinned.' },
};

export type PinFileKind = 'python' | 'notebook' | 'shell' | 'yaml' | 'modelfile';
export type PinSyntax = 'python' | 'shell' | 'yaml' | 'json';

export interface PinHit {
  rule: PinRule;
  path: string;
  /** 1-based line in the file as stored (for a notebook, in the JSON). */
  line: number;
  /** What made the download: `AutoModel.from_pretrained`, `vllm serve`, `base_model:`. */
  api: string;
  /** The literal repo id, when the file has one. */
  repo?: string;
  repoType: 'model' | 'dataset';
  /** The floating revision as written, for `pin/hf-floating-revision`. */
  revision?: string;
  /** How a fix is spelled in this file. */
  syntax: PinSyntax;
  /** Set only by `scanModelRefs`: the download IS pinned, and `revision` is the commit. */
  pinned?: boolean;
  /** Set only by `scanModelRefs`: the call passes `code_revision=` / `--code-revision`. */
  codeRevision?: boolean;
  /**
   * Set only by `scanModelRefs`: where a value came from when it was not written at the call (`MODEL = "..."`, an env var, a metadata record).
   * `default` is an id that reaches the call only when nothing overrides it: a parameter default, an argparse default, an env fallback.
   */
  via?: 'variable' | 'record' | 'env' | 'default' | 'config';
  /** Set only by `scanModelRefs`: loaded through a LangChain / LlamaIndex embedding class, where a pin goes in its own keyword and not on the call. */
  wrapper?: boolean;
  /**
   * Set only by `scanModelRefs`: whether this reference can run the repository's Python.
   * Env hits: the same file sets TRUST_REMOTE_CODE (serving images run repo Python only then).
   * Python loads: the call passes `trust_remote_code` (anything but a literal False); transformers runs no repo code without it.
   * Left unset where the file does not say: a download-only call, a metadata record, a launch line.
   */
  trustRemoteCode?: boolean;
  /** Set only by `scanModelRefs`: the repo is a LoRA adapter (`PeftModel.from_pretrained(base, id)`, `--lora-modules name=id`). */
  adapter?: boolean;
  /** Set only by `scanModelRefs`, on an adapter passed to a launch line: the model that line serves it on. */
  servedBase?: string;
  /** Set only by `scanModelRefs`: the hit is the base an exported adapter in this directory names (`adapter_config.json`). */
  edge?: 'adapter-base';
  /** Set only by `scanModelRefs`, on a deployment manifest: how this format takes a commit, so the fix can be written in the file's own terms. */
  pinHint?: ManifestPinHint;
}

/** Where a deployment manifest names its model, by how that format takes a commit. */
export type ManifestPinHint = 'kserve-uri' | 'uri' | 'kserve-arg' | 'engine-arg' | 'ray-serve' | 'vllm-stack' | 'manifest' | 'ollama' | 'nim' | 'aibrix' | 'nimcache' | 'llmd-modelservice';

/**
 * `scanModelRefs` reads the same files with the same rules but also keeps the
 * downloads that are pinned, because `neurarch scan` compares a pinned commit
 * with what upstream has now. The scanners are synchronous, so a module flag
 * set and cleared around one call cannot leak into another.
 */
let KEEP_PINNED = false;

const HEX7 = /^[0-9a-fA-F]{7,}$/;
/** A Hub id: `name` or `org/name`. Two slashes is a path. */
const HUB_ID = /^[A-Za-z0-9][\w.-]*(?:\/[\w.-]+)?$/;
const LOCAL = /^(?:\.{1,2}\/|\/|~)/;

export const isPinnedRevision = (rev: string) => HEX7.test(rev);
const looksLocal = (s: string) => LOCAL.test(s) || (s.match(/\//g)?.length ?? 0) >= 2 || /\\/.test(s);

export function pinFileKind(path: string): PinFileKind | null {
  const base = path.split('/').pop() ?? path;
  if (/\.py$/i.test(base)) return 'python';
  if (/\.ipynb$/i.test(base)) return 'notebook';
  if (/\.ya?ml$/i.test(base)) return 'yaml';
  if (/\.(sh|bash|zsh|slurm|sbatch)$/i.test(base) || /^Dockerfile/i.test(base) || /\.dockerfile$/i.test(base)) return 'shell';
  // Ollama's build file: `FROM hf.co/<org>/<repo>[:<quant>]` pulls from the Hub like `ollama pull` does.
  if (/^Modelfile(?:[.-][\w.-]+)?$/.test(base) || /\.modelfile$/i.test(base)) return 'modelfile';
  return null;
}

/** Files `neurarch scan` reads beyond pin-check's: an exported LoRA adapter's config, which names its base. */
export type RefFileKind = PinFileKind | 'adapter' | 'json-config';
/** A model's own files and tool configs: JSON that is never a job or serving config. */
const NOT_A_CONFIG_JSON = /^(config|generation_config|preprocessor_config|processor_config|tokenizer|tokenizer_config|special_tokens_map|added_tokens|vocab|package|package-lock|composer|tsconfig[\w.-]*|jsconfig|\.?eslintrc|renovate|lerna|turbo|vercel|manifest|[\w.-]+\.schema)\.json$/i;
export function refFileKind(path: string): RefFileKind | null {
  const base = path.split('/').pop() ?? path;
  if (base === 'adapter_config.json') return 'adapter';
  if (/\.json$/i.test(base)) return NOT_A_CONFIG_JSON.test(base) ? null : 'json-config';
  return pinFileKind(path);
}

/** Keys a training or serving JSON config names a Hub model under; the revision is a sibling key. */
const CONFIG_MODEL_KEYS = new Set(['model_path', 'model_name_or_path', 'base_model', 'pretrained_model_name_or_path', 'model_id', 'reward_model', 'reward_model_path', 'teacher_model', 'ref_model', 'policy_model']);
const CONFIG_REVISION_KEYS = ['revision', 'model_revision'];

/**
 * A JSON training or serving config (a job file, an eval config, an axolotl or TRL export as JSON) that
 * names a Hub model under one of the keys above. The id must look like org/name; whether the Hub knows it
 * is the caller's to ask, and `neurarch scan` drops a config value the Hub does not answer for, since a
 * key like `model_id` also holds API model names.
 */
export function scanConfigJson(text: string, path: string): PinHit[] {
  if (text.length > 2_000_000) return [];
  let c: unknown;
  try { c = JSON.parse(text); } catch { return []; }
  const out: PinHit[] = [];
  const seen = new Set<string>();
  const visit = (node: unknown, depth: number) => {
    if (depth > 8 || !node || typeof node !== 'object') return;
    if (Array.isArray(node)) { for (const x of node) visit(x, depth + 1); return; }
    const o = node as Record<string, unknown>;
    for (const [k, v] of Object.entries(o)) {
      if (CONFIG_MODEL_KEYS.has(k) && typeof v === 'string' && v.includes('/') && !looksLocal(v) && HUB_ID.test(v) && !seen.has(`${k}|${v}`)) {
        seen.add(`${k}|${v}`);
        const revKey = CONFIG_REVISION_KEYS.find((r) => typeof o[r] === 'string' && o[r]);
        const rev = revKey ? (o[revKey] as string) : undefined;
        const at = text.search(new RegExp(`"${k}"\\s*:\\s*"${v.replace(/[.*+?^${}()|[\]\\/]/g, '\\$&')}"`));
        const line = at < 0 ? 1 : text.slice(0, at).split('\n').length;
        const pinned = !!rev && /^[0-9a-f]{40}$/.test(rev);
        out.push({ rule: rev ? 'pin/hf-floating-revision' : 'pin/hf-unpinned', path, line, api: `${k}:`, repo: v, repoType: 'model', revision: rev, syntax: 'json', via: 'config', ...(pinned ? { pinned: true } : {}) });
      } else visit(v, depth + 1);
    }
  };
  visit(c, 0);
  return out;
}

/**
 * The serving engine a deployment file names, with its version when the file
 * states one (an image tag, a pip pin). Read because what an engine does with a
 * model is a property of the engine build: vLLM shipped 31 releases in 2026.
 */
export function engineIn(text: string): { name: 'vllm' | 'sglang'; version?: string } | undefined {
  // `lmcache/vllm-openai` is LMCache's build and its tag is LMCache's version, not vLLM's.
  const v = /vllm\/vllm-openai:v?(\d+\.\d+(?:\.\d+)?)/.exec(text) ?? /\bvllm(?:\[[\w,]+\])?==(\d+\.\d+(?:\.\d+)?)/.exec(text) ?? /(?<!lmcache\/)vllm-openai:v?(\d+\.\d+(?:\.\d+)?)/.exec(text)
    // Helm values split the image: `repository: vllm/vllm-openai` with `tag: v0.14.0` beside it.
    ?? /repository:\s*["']?(?:docker\.io\/)?vllm\/vllm-openai["']?\s*\n\s*tag:\s*["']?v?(\d+\.\d+(?:\.\d+)?)/.exec(text);
  if (v) return { name: 'vllm', version: v[1] };
  const sg = /lmsysorg\/sglang:v?(\d+\.\d+(?:\.\d+)?)/.exec(text) ?? /\bsglang(?:\[[\w,]+\])?==(\d+\.\d+(?:\.\d+)?)/.exec(text);
  if (sg) return { name: 'sglang', version: sg[1] };
  if (/\bvllm serve\b|vllm\.entrypoints|vllm\/vllm-openai/.test(text)) return { name: 'vllm' };
  if (/sglang\.launch_server|lmsysorg\/sglang/.test(text)) return { name: 'sglang' };
  return undefined;
}

/** An exported adapter's config: the base it names, and the commit if it recorded one. */
export function scanAdapterConfig(text: string, path: string): PinHit[] {
  let c: unknown;
  try { c = JSON.parse(text); } catch { return []; }
  if (!c || typeof c !== 'object') return [];
  const o = c as Record<string, unknown>;
  const base = o.base_model_name_or_path;
  if (typeof base !== 'string' || !base.includes('/') || looksLocal(base) || !HUB_ID.test(base)) return [];
  const rev = typeof o.revision === 'string' && o.revision ? o.revision : undefined;
  const at = text.search(/"base_model_name_or_path"\s*:/);
  const line = at < 0 ? 1 : text.slice(0, at).split('\n').length;
  const pinned = !!rev && /^[0-9a-f]{40}$/.test(rev);
  return [{ rule: rev ? 'pin/hf-floating-revision' : 'pin/hf-unpinned', path, line, api: 'adapter_config.json', repo: base, repoType: 'model', revision: rev, syntax: 'json', ...(pinned ? { pinned } : {}), edge: 'adapter-base' }];
}

// ── Python ───────────────────────────────────────────────────────────────────

type Tok =
  | { t: 'name'; v: string; at: number }
  | { t: 'str'; v: string | null; at: number; end: number } // v null: an f-string
  | { t: 'op'; v: string; at: number }
  | { t: 'num'; v: string; at: number };

/** Tokens of a Python source, comments dropped, strings decoded. Tolerant: never throws. */
export function pyTokens(src: string): Tok[] {
  const out: Tok[] = [];
  let i = 0;
  const n = src.length;
  while (i < n) {
    const ch = src[i];
    if (ch === '#') { while (i < n && src[i] !== '\n') i++; continue; }
    if (ch === ' ' || ch === '\t' || ch === '\n' || ch === '\r' || ch === '\\' || ch === '\f') { i++; continue; }
    // string, with an optional prefix
    const pm = /^([rRbBuUfF]{0,2})(['"])/.exec(src.slice(i, i + 4));
    if (pm && (pm[1] === '' || /^(r|b|u|f|rb|br|fr|rf)$/i.test(pm[1]))) {
      const start = i;
      const prefix = pm[1].toLowerCase();
      const q = pm[2];
      i += pm[1].length;
      const triple = src.startsWith(q.repeat(3), i);
      const delim = triple ? q.repeat(3) : q;
      i += delim.length;
      let val = '';
      while (i < n) {
        if (src.startsWith(delim, i)) { i += delim.length; break; }
        const c = src[i];
        if (!triple && c === '\n') break; // unterminated: stop at the line
        if (c === '\\' && !prefix.includes('r')) {
          const nx = src[i + 1];
          val += nx === 'n' ? '\n' : nx === 't' ? '\t' : nx === '\n' ? '' : nx ?? '';
          i += 2;
          continue;
        }
        val += c;
        i++;
      }
      out.push({ t: 'str', v: prefix.includes('f') ? null : val, at: start, end: i });
      continue;
    }
    if (/[A-Za-z_]/.test(ch)) {
      const s = i;
      while (i < n && /\w/.test(src[i])) i++;
      out.push({ t: 'name', v: src.slice(s, i), at: s });
      continue;
    }
    if (/[0-9]/.test(ch)) {
      const s = i;
      while (i < n && /[\w.]/.test(src[i])) i++;
      out.push({ t: 'num', v: src.slice(s, i), at: s });
      continue;
    }
    const two = src.slice(i, i + 2);
    if (['**', '==', '!=', '<=', '>=', ':=', '->'].includes(two)) { out.push({ t: 'op', v: two, at: i }); i += 2; continue; }
    out.push({ t: 'op', v: ch, at: i });
    i++;
  }
  return out;
}

const nameOf = (t: Tok | undefined): string | undefined => (t?.t === 'name' ? t.v : undefined);

/** `import a.b as c` / `from a.b import c as d` -> local name -> dotted origin. */
function pyImports(toks: Tok[]): Map<string, string> {
  const m = new Map<string, string>();
  const dotted = (k: number): [string, number] => {
    let s = '';
    while (toks[k]?.t === 'op' && toks[k].v === '.') { s += '.'; k++; } // relative import
    if (toks[k]?.t !== 'name') return [s, k];
    s += toks[k++].v;
    while (toks[k]?.t === 'op' && toks[k].v === '.' && toks[k + 1]?.t === 'name') { s += `.${toks[k + 1].v}`; k += 2; }
    return [s, k];
  };
  const fromImport = new Set<number>(); // the `import` of a `from x import y`
  for (let k = 0; k < toks.length; k++) {
    const t = toks[k];
    if (t.t !== 'name') continue;
    if (t.v === 'import' && !fromImport.has(k)) {
      // import a.b [as c], d
      let j = k + 1;
      for (;;) {
        const [mod, after] = dotted(j);
        if (!mod) break;
        j = after;
        let local = mod.split('.')[0];
        const alias = nameOf(toks[j]) === 'as' ? nameOf(toks[j + 1]) : undefined;
        if (alias) { local = alias; m.set(local, mod); j += 2; } else m.set(local, local);
        if (toks[j]?.t === 'op' && toks[j].v === ',') { j++; continue; }
        break;
      }
    } else if (t.v === 'from') {
      const [mod, after] = dotted(k + 1);
      if (!mod || toks[after]?.v !== 'import') continue;
      fromImport.add(after);
      let j = after + 1;
      if (toks[j]?.v === '(') j++;
      for (let name = nameOf(toks[j]); name !== undefined; name = nameOf(toks[j])) {
        let local = name;
        j++;
        const alias = nameOf(toks[j]) === 'as' ? nameOf(toks[j + 1]) : undefined;
        if (alias) { local = alias; j += 2; }
        m.set(local, `${mod}.${name}`);
        if (toks[j]?.v === ',') { j++; continue; }
        break;
      }
    }
  }
  return m;
}

const HF_MODULES = ['transformers', 'datasets', 'huggingface_hub', 'diffusers', 'peft', 'sentence_transformers'];
const isHfOrigin = (origin: string | undefined) => !!origin && HF_MODULES.includes(origin.split('.')[0]);

interface Arg { kw?: string; star?: '*' | '**'; toks: Tok[] }

/** The arguments of the call whose `(` is at `open`; returns the index after `)`. */
function pyArgs(toks: Tok[], open: number): { args: Arg[]; close: number } {
  const args: Arg[] = [];
  let depth = 0;
  let cur: Tok[] = [];
  let k = open + 1;
  const flush = () => {
    if (!cur.length) return;
    if (cur[0].t === 'op' && (cur[0].v === '*' || cur[0].v === '**')) args.push({ star: cur[0].v as '*' | '**', toks: cur.slice(1) });
    else if (cur[0].t === 'name' && cur[1]?.t === 'op' && cur[1].v === '=') args.push({ kw: cur[0].v, toks: cur.slice(2) });
    else args.push({ toks: cur });
    cur = [];
  };
  for (; k < toks.length; k++) {
    const t = toks[k];
    if (t.t === 'op' && '([{'.includes(t.v)) depth++;
    if (t.t === 'op' && ')]}'.includes(t.v)) {
      if (depth === 0) { flush(); return { args, close: k }; }
      depth--;
    }
    if (depth === 0 && t.t === 'op' && t.v === ',') { flush(); continue; }
    cur.push(t);
  }
  flush();
  return { args, close: toks.length - 1 };
}

/** A literal string argument (implicit concatenation included), or undefined. */
function literal(a: Arg | undefined): string | undefined {
  if (!a || !a.toks.length || !a.toks.every((t) => t.t === 'str')) return undefined;
  const parts = a.toks.map((t) => (t as Extract<Tok, { t: 'str' }>).v);
  return parts.some((p) => p == null) ? undefined : parts.join('');
}
const isTrue = (a: Arg | undefined) => !!a && a.toks.length === 1 && a.toks[0].t === 'name' && a.toks[0].v === 'True';

const CALLS: Record<string, { repoKw: string[]; repoPos: number; repoType: 'model' | 'dataset' }> = {
  from_pretrained: { repoKw: ['pretrained_model_name_or_path', 'repo_id'], repoPos: 0, repoType: 'model' },
  load_dataset: { repoKw: ['path'], repoPos: 0, repoType: 'dataset' },
  hf_hub_download: { repoKw: ['repo_id'], repoPos: 0, repoType: 'model' },
  snapshot_download: { repoKw: ['repo_id'], repoPos: 0, repoType: 'model' },
  pipeline: { repoKw: ['model'], repoPos: 1, repoType: 'model' },
  // sentence-transformers downloads from the Hub too, and is how most embedding
  // models with remote code are loaded (167 of 353 public files sampled on
  // 2026-11-17 that name one of the cross-repository models).
  SentenceTransformer: { repoKw: ['model_name_or_path'], repoPos: 0, repoType: 'model' },
  CrossEncoder: { repoKw: ['model_name_or_path', 'model_name'], repoPos: 0, repoType: 'model' },
  SparseEncoder: { repoKw: ['model_name_or_path'], repoPos: 0, repoType: 'model' },
};

const lineAt = (starts: number[], off: number) => {
  let lo = 0;
  let hi = starts.length - 1;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (starts[mid] <= off) lo = mid; else hi = mid - 1; }
  return lo + 1;
};
const lineStarts = (src: string) => { const s = [0]; for (let i = 0; i < src.length; i++) if (src[i] === '\n') s.push(i + 1); return s; };
const NOSEC = /#\s*nosec\b(?!\s*:?\s*[A-Z]\d)|#\s*nosec\b[^\n]*\bB615\b/;

/**
 * `NAME = "literal"` assignments outside any bracket, for `scanModelRefs`
 * only: `MODEL_ID = "org/model"` then `from_pretrained(MODEL_ID, revision=REV)`
 * is how evaluation harnesses and serving code usually spell a pin. A name
 * assigned two different values is dropped, because which one reaches the
 * call is not in the file. pin-check keeps Bandit's rule (a variable is not
 * judged), so this never changes its findings.
 */
export function pyStringConstants(toks: Tok[]): Map<string, string> {
  const seen = new Map<string, string | null>();
  let depth = 0;
  for (let k = 0; k < toks.length; k++) {
    const t = toks[k];
    if (t.t === 'op' && '([{'.includes(t.v)) depth++;
    else if (t.t === 'op' && ')]}'.includes(t.v)) depth = Math.max(0, depth - 1);
    if (depth || t.t !== 'name' || toks[k + 1]?.t !== 'op' || toks[k + 1].v !== '=') continue;
    if (k > 0 && toks[k - 1].t === 'op' && toks[k - 1].v === '.') continue; // self.x = ...
    const v = toks[k + 2];
    const after = toks[k + 3];
    const single = v?.t === 'str' && v.v != null && !(after?.t === 'str') && !(after?.t === 'op' && ['.', '+', '[', '(', '%'].includes(after.v));
    const value = single ? (v as Extract<Tok, { t: 'str' }>).v! : null;
    if (!seen.has(t.v)) seen.set(t.v, value);
    else if (seen.get(t.v) !== value) seen.set(t.v, null);
  }
  const out = new Map<string, string>();
  for (const [k, v] of seen) if (v != null) out.set(k, v);
  return out;
}

/** `os.getenv("K", "literal")` / `os.environ.get("K", "literal")` starting at `k`: the fallback, and the index of the closing `)`. */
function envFallback(toks: Tok[], k: number): { value: string; close: number } | undefined {
  let j = k;
  if (nameOf(toks[j]) === 'os' && toks[j + 1]?.t === 'op' && toks[j + 1].v === '.') j += 2;
  if (nameOf(toks[j]) === 'environ' && toks[j + 1]?.t === 'op' && toks[j + 1].v === '.' && nameOf(toks[j + 2]) === 'get') j += 2;
  else if (nameOf(toks[j]) !== 'getenv') return undefined;
  if (toks[j + 1]?.t !== 'op' || toks[j + 1].v !== '(') return undefined;
  const { args, close } = pyArgs(toks, j + 1);
  const fb = args.length === 2 && !args[1].kw ? literal(args[1]) : literal(args.find((a) => a.kw === 'default'));
  return fb === undefined ? undefined : { value: fb, close };
}

interface Resolved { value: string; via: 'variable' | 'default' }

/**
 * For `scanModelRefs` only: ids that reach a load without being written at it.
 * Of 353 public files sampled on 2026-11-17 that name a model importing code
 * from another repository, 149 were not reported because the id sat in a
 * parameter default, an argparse default, an instance attribute or an env
 * fallback and the call passed a name. Each of these is the id that loads
 * when nothing overrides it, so the hit carries `via: 'default'`.
 */
function pyIdSources(toks: Tok[], starts: number[], consts: Map<string, string>) {
  const lineOfTok = (k: number) => lineAt(starts, toks[k].at);
  const colOfTok = (k: number) => toks[k].at - starts[lineOfTok(k) - 1];
  // def NAME(params): the token span of the body, and each parameter's string default (null: declared, no string default).
  const scopes: Array<{ from: number; to: number; params: Map<string, string | null> }> = [];
  for (let k = 0; k + 2 < toks.length; k++) {
    if (nameOf(toks[k]) !== 'def' || toks[k + 1].t !== 'name' || toks[k + 2].t !== 'op' || toks[k + 2].v !== '(') continue;
    const { args, close } = pyArgs(toks, k + 2);
    const params = new Map<string, string | null>();
    for (const a of args) {
      if (a.star) continue;
      const name = a.kw ?? nameOf(a.toks[0]);
      if (!name) continue;
      let value: Arg | undefined = a.kw ? a : undefined;
      if (!a.kw) {
        // name: annotation = value
        let depth = 0;
        let eq = -1;
        a.toks.forEach((t, i) => {
          if (t.t !== 'op') return;
          if ('([{'.includes(t.v)) depth++;
          else if (')]}'.includes(t.v)) depth--;
          else if (t.v === '=' && depth === 0) eq = i;
        });
        if (eq > 0) value = { toks: a.toks.slice(eq + 1) };
      }
      params.set(name, literal(value) ?? null);
    }
    // The body runs until a line starts at or left of the `def`, outside any bracket.
    const col = colOfTok(k);
    let to = toks.length;
    let depth = 0;
    for (let j = close + 1; j < toks.length; j++) {
      const t = toks[j];
      if (t.t === 'op' && '([{'.includes(t.v)) depth++;
      else if (t.t === 'op' && ')]}'.includes(t.v)) depth = Math.max(0, depth - 1);
      else if (depth === 0 && lineOfTok(j) !== lineOfTok(j - 1) && lineOfTok(j) > lineOfTok(close) && colOfTok(j) <= col) { to = j; break; }
    }
    scopes.push({ from: close, to, params });
  }
  const paramDefault = (name: string, at: number): string | undefined => {
    let best: (typeof scopes)[number] | undefined;
    for (const s of scopes) if (at > s.from && at < s.to && s.params.has(name) && (!best || s.from > best.from)) best = s;
    return best?.params.get(name) ?? undefined;
  };

  // parser.add_argument("--model-name", default="org/model") and parser.set_defaults(model_name="org/model")
  const argDefaults = new Map<string, string | null>();
  const setArg = (dest: string, v: string) => argDefaults.set(dest, argDefaults.has(dest) && argDefaults.get(dest) !== v ? null : v);
  for (let k = 1; k + 1 < toks.length; k++) {
    const n = nameOf(toks[k]);
    if ((n !== 'add_argument' && n !== 'set_defaults') || toks[k - 1].t !== 'op' || toks[k - 1].v !== '.' || toks[k + 1].t !== 'op' || toks[k + 1].v !== '(') continue;
    const { args } = pyArgs(toks, k + 1);
    if (n === 'set_defaults') { for (const a of args) { const v = a.kw ? literal(a) : undefined; if (a.kw && v !== undefined) setArg(a.kw, v); } continue; }
    const dflt = literal(args.find((a) => a.kw === 'default'));
    if (dflt === undefined) continue;
    const flags = args.filter((a) => !a.kw && !a.star).map((a) => literal(a)).filter((x): x is string => x !== undefined);
    const dest = literal(args.find((a) => a.kw === 'dest')) ?? (flags.find((f) => f.startsWith('--')) ?? flags.find((f) => !f.startsWith('-')))?.replace(/^--/, '').replace(/-/g, '_');
    if (dest) setArg(dest, dflt);
  }

  // NAME = os.getenv("K", "org/model") (one value per name, like the string constants)
  const envConsts = new Map<string, string | null>();
  // self.x = "org/model" | self.x = name
  const attrs = new Map<string, Resolved | null>();
  let depth = 0;
  for (let k = 0; k < toks.length; k++) {
    const t = toks[k];
    if (t.t === 'op' && '([{'.includes(t.v)) depth++;
    else if (t.t === 'op' && ')]}'.includes(t.v)) depth = Math.max(0, depth - 1);
    if (depth || t.t !== 'name') continue;
    const eqAt = toks[k + 1]?.t === 'op' && toks[k + 1].v === '=' ? k + 1 : -1;
    if (eqAt < 0) continue;
    const isAttr = k >= 2 && toks[k - 1].t === 'op' && toks[k - 1].v === '.' && (nameOf(toks[k - 2]) === 'self' || nameOf(toks[k - 2]) === 'cls') && !(toks[k - 3]?.t === 'op' && toks[k - 3].v === '.');
    if (k > 0 && toks[k - 1].t === 'op' && toks[k - 1].v === '.' && !isAttr) continue;
    const v = toks[eqAt + 1];
    if (!v) continue;
    const env = envFallback(toks, eqAt + 1);
    const endsAt = env ? env.close : eqAt + 1;
    const after = toks[endsAt + 1];
    const alone = !after || lineOfTok(endsAt + 1) !== lineOfTok(endsAt);
    let r: Resolved | null = null;
    if (alone && env) r = { value: env.value, via: 'default' };
    else if (alone && v.t === 'str' && v.v != null) r = { value: v.v, via: 'variable' };
    else if (alone && v.t === 'name' && isAttr) {
      const d = paramDefault(v.v, k);
      const c = d === undefined ? consts.get(v.v) : undefined;
      r = d !== undefined ? { value: d, via: 'default' } : c !== undefined ? { value: c, via: 'variable' } : null;
    }
    if (isAttr) attrs.set(t.v, attrs.has(t.v) && attrs.get(t.v)?.value !== r?.value ? null : r);
    else if (env) envConsts.set(t.v, envConsts.has(t.v) && envConsts.get(t.v) !== (alone ? env.value : null) ? null : alone ? env.value : null);
  }

  /** The id an argument resolves to at token `at`, when the file settles it. */
  return (a: Arg | undefined, at: number): Resolved | undefined => {
    if (!a || !a.toks.length) return undefined;
    const ts = a.toks;
    const isOp = (t: Tok | undefined, v: string) => t?.t === 'op' && t.v === v;
    if (ts.length === 1 && ts[0].t === 'name') {
      const d = paramDefault(ts[0].v, at);
      if (d !== undefined) return { value: d, via: 'default' };
      const e = envConsts.get(ts[0].v);
      if (e != null && !consts.has(ts[0].v)) return { value: e, via: 'default' };
      const c = consts.get(ts[0].v);
      return c === undefined ? undefined : { value: c, via: 'variable' };
    }
    if (ts.length === 3 && ts[0].t === 'name' && isOp(ts[1], '.') && ts[2].t === 'name') {
      if (ts[0].v === 'self' || ts[0].v === 'cls') {
        const r = attrs.get(ts[2].v);
        if (r) return r;
        const c = attrs.has(ts[2].v) ? undefined : consts.get(ts[2].v); // a class attribute
        return c === undefined ? undefined : { value: c, via: 'variable' };
      }
      const d = argDefaults.get(ts[2].v);
      return d == null ? undefined : { value: d, via: 'default' };
    }
    // name or "org/model"   |   name if name else "org/model"
    const last = ts[ts.length - 1];
    if (last.t === 'str' && last.v != null && ((ts.length === 3 && ts[0].t === 'name' && nameOf(ts[1]) === 'or') || (ts.length === 5 && ts[0].t === 'name' && nameOf(ts[1]) === 'if' && nameOf(ts[3]) === 'else'))) return { value: last.v, via: 'default' };
    const env = envFallback(ts, 0);
    if (env && env.close === ts.length - 1) return { value: env.value, via: 'default' };
    return undefined;
  };
}

/** Embedding classes that download from the Hub through sentence-transformers; read by `scanModelRefs` only. */
const WRAPPER_CALLS: Record<string, { repoKw: string[]; repoPos: number }> = {
  HuggingFaceEmbedding: { repoKw: ['model_name'], repoPos: 0 }, // llama_index
  HuggingFaceEmbeddings: { repoKw: ['model_name'], repoPos: -1 }, // langchain: keyword only
  HuggingFaceBgeEmbeddings: { repoKw: ['model_name'], repoPos: -1 },
};
const WRAPPER_MODULES = ['llama_index', 'langchain', 'langchain_huggingface', 'langchain_community'];
const isWrapperOrigin = (origin: string | undefined) => !!origin && WRAPPER_MODULES.includes(origin.split('.')[0]);

/**
 * vLLM's offline and engine entry points: `LLM(model=...)`, `vllm.LLM(...)`, and the engine arguments
 * `EngineArgs(...)` / `AsyncEngineArgs(...)` that `LLMEngine.from_engine_args` and
 * `AsyncLLMEngine.from_engine_args` take. Each downloads its model from the Hub like a `vllm serve`.
 * Read only when the name comes from vllm, so a `LLM` class from another library is not one.
 */
const VLLM_CALLS: Record<string, { repoKw: string[]; repoPos: number }> = {
  LLM: { repoKw: ['model'], repoPos: 0 },
  EngineArgs: { repoKw: ['model'], repoPos: -1 },
  AsyncEngineArgs: { repoKw: ['model'], repoPos: -1 },
};
const isVllmOrigin = (origin: string | undefined) => !!origin && origin.split('.')[0] === 'vllm';

/** Keywords that name a Hub model in a metadata record such as MTEB's `ModelMeta(name=..., revision=...)`. */
const RECORD_NAME_KWS = ['name', 'model', 'model_name', 'model_id', 'repo_id', 'hf_model_id', 'model_name_or_path'];

/** Hits in Python source. `lineOf` maps a 1-based line of `src` to the line reported. */
export function scanPython(src: string, path: string, lineOf: (l: number) => number = (l) => l): PinHit[] {
  const toks = pyTokens(src);
  const imports = pyImports(toks);
  const hfImported = [...imports.values()].some(isHfOrigin) || (KEEP_PINNED && [...imports.values()].some((o) => isWrapperOrigin(o) || isVllmOrigin(o)));
  if (!hfImported && !KEEP_PINNED) return [];
  const starts = lineStarts(src);
  const lines = src.split('\n');
  const hits: PinHit[] = [];
  const consts = KEEP_PINNED ? pyStringConstants(toks) : new Map<string, string>();
  const named = (a: Arg | undefined): string | undefined => (a && a.toks.length === 1 && a.toks[0].t === 'name' ? consts.get(a.toks[0].v) : undefined);
  const idSource = KEEP_PINNED ? pyIdSources(toks, starts, consts) : undefined;
  const callSpan = (k: number, close: number) => [lineAt(starts, toks[k].at), lineAt(starts, toks[close]?.at ?? toks[k].at)] as const;
  if (KEEP_PINNED) {
    // Metadata records: any call carrying a Hub id and a commit, whether or not it downloads here.
    for (let k = 0; k < toks.length; k++) {
      const t = toks[k];
      if (t.t !== 'name' || CALLS[t.v] || toks[k + 1]?.t !== 'op' || toks[k + 1].v !== '(') continue;
      if (k > 0 && toks[k - 1].t === 'name' && toks[k - 1].v === 'def') continue;
      const { args, close } = pyArgs(toks, k + 1);
      const kw = (name: string) => args.find((a) => a.kw === name);
      const revArg = kw('revision');
      const rev = literal(revArg) ?? named(revArg);
      if (!rev || !isPinnedRevision(rev)) continue;
      const nameArg = RECORD_NAME_KWS.map(kw).find(Boolean);
      const repo = literal(nameArg) ?? named(nameArg);
      if (!repo || !repo.includes('/') || looksLocal(repo) || !HUB_ID.test(repo)) continue;
      const [first, last] = callSpan(k, close);
      if (lines.slice(first - 1, last).some((l) => NOSEC.test(l))) continue;
      hits.push({ rule: 'pin/hf-floating-revision', path, line: lineOf(first), api: t.v, repo, repoType: 'model', revision: rev, syntax: 'python', pinned: true, via: 'record', ...(lines.slice(first - 1, last).some((l) => /code_revision/.test(l)) ? { codeRevision: true } : {}) });
    }
  }
  if (KEEP_PINNED) {
    // Pin tables: a dict literal that maps Hub ids to commits (`HF_MODEL_REVISIONS = {"org/model": "<40 hex>"}`).
    // Teams that pin by hand keep one of these next to a loader that looks the commit up, so the pin is not at any call.
    for (let k = 0; k < toks.length; k++) {
      if (toks[k].t !== 'op' || toks[k].v !== '{') continue;
      let depth = 1;
      let owner: string | undefined;
      let nest = 0; // inside a type annotation's brackets: dict[str, str]
      for (let b = k - 1; b >= 0 && b >= k - 20; b--) {
        const x = toks[b];
        if (x.t === 'op' && (x.v === ']' || x.v === ')')) { nest++; continue; }
        if (x.t === 'op' && (x.v === '[' || x.v === '(')) { if (nest > 0) { nest--; continue; } break; }
        if (nest > 0) continue;
        if (x.t === 'op' && (x.v === ',' || x.v === '{')) break;
        if (x.t === 'name' && toks[b + 1]?.t === 'op' && (toks[b + 1].v === '=' || toks[b + 1].v === ':') && (b === 0 || lineAt(starts, toks[b - 1].at) !== lineAt(starts, x.at))) { owner = x.v; break; }
      }
      for (let j = k + 1; j < toks.length && depth > 0; j++) {
        const x = toks[j];
        if (x.t === 'op' && (x.v === '{' || x.v === '[' || x.v === '(')) { depth++; continue; }
        if (x.t === 'op' && (x.v === '}' || x.v === ']' || x.v === ')')) { depth--; continue; }
        if (depth !== 1 || x.t !== 'str' || x.v == null) continue;
        const colon = toks[j + 1];
        const val = toks[j + 2];
        const after = toks[j + 3];
        if (colon?.t !== 'op' || colon.v !== ':' || val?.t !== 'str' || val.v == null) continue;
        if (after && !(after.t === 'op' && (after.v === ',' || after.v === '}'))) continue;
        if (!/^[0-9a-f]{40}$/.test(val.v) || !x.v.includes('/') || looksLocal(x.v) || !HUB_ID.test(x.v)) continue;
        const ln = lineAt(starts, x.at);
        if (NOSEC.test(lines[ln - 1] ?? '')) continue;
        hits.push({ rule: 'pin/hf-floating-revision', path, line: lineOf(ln), api: owner ?? 'pin table', repo: x.v, repoType: 'model', revision: val.v, syntax: 'python', pinned: true, via: 'record' });
      }
    }
  }
  if (!hfImported) return hits;
  for (let k = 0; k < toks.length; k++) {
    const t = toks[k];
    if (t.t !== 'name') continue;
    const wrapper = KEEP_PINNED && !CALLS[t.v] ? WRAPPER_CALLS[t.v] : undefined;
    const engineCall = KEEP_PINNED && !CALLS[t.v] && !wrapper ? VLLM_CALLS[t.v] : undefined;
    if ((!CALLS[t.v] && !wrapper && !engineCall) || toks[k + 1]?.t !== 'op' || toks[k + 1].v !== '(') continue;
    if (k > 0 && toks[k - 1].t === 'name' && toks[k - 1].v === 'def') continue;
    const spec = wrapper ? { ...wrapper, repoType: 'model' as const } : engineCall ? { ...engineCall, repoType: 'model' as const } : CALLS[t.v];
    // receiver chain a.b.c.<call>
    const chain: string[] = [t.v];
    let r = k - 1;
    while (r >= 1 && toks[r].t === 'op' && toks[r].v === '.' && nameOf(toks[r - 1]) !== undefined) { chain.unshift(nameOf(toks[r - 1])!); r -= 2; }
    if (r >= 0 && toks[r].t === 'op' && toks[r].v === '.') continue; // (expr).from_pretrained: receiver is not a name
    const root = chain[0];
    const origin = imports.get(root);
    const resolvesHf = wrapper ? isWrapperOrigin(origin) : engineCall ? isVllmOrigin(origin) : isHfOrigin(origin);
    if (engineCall && !resolvesHf) continue; // a LLM / EngineArgs that is not vLLM's
    // A bare call (load_dataset, pipeline, ...) must be the HF one; a method
    // call through an unresolved receiver is judged by its argument below.
    if (chain.length === 1 && !resolvesHf) continue;
    if (t.v === 'pipeline' && !(origin ?? '').startsWith('transformers')) continue;
    const { args, close } = pyArgs(toks, k + 1);
    const firstLine = lineAt(starts, toks[k - (chain.length - 1) * 2].at);
    const lastLine = lineAt(starts, toks[close]?.at ?? t.at);
    if (lines.slice(firstLine - 1, lastLine).some((l) => NOSEC.test(l))) continue;
    const kw = (name: string) => args.find((a) => a.kw === name);
    if (args.some((a) => a.star === '**')) continue;
    if (isTrue(kw('local_files_only'))) continue;
    let revArg = kw('revision') ?? kw('commit_id');
    if (wrapper && !revArg) {
      // LangChain carries the pin in model_kwargs={"revision": "..."}; a dict this file does not spell out cannot be judged.
      const mk = kw('model_kwargs');
      const at = mk ? mk.toks.findIndex((x, i) => x.t === 'str' && x.v === 'revision' && mk.toks[i + 1]?.t === 'op' && mk.toks[i + 1].v === ':') : -1;
      if (mk && at >= 0) revArg = { toks: [mk.toks[at + 2]].filter(Boolean) };
      else if (mk && !(mk.toks[0]?.t === 'op' && mk.toks[0].v === '{') && /['"]revision['"]/.test(src)) continue;
    }
    let revision: string | undefined;
    let via: PinHit['via'];
    if (revArg) {
      let v = literal(revArg);
      if (v === undefined && (v = named(revArg)) !== undefined) via = 'variable';
      if (v === undefined) continue; // an expression: its value is not in this file (Bandit's rule)
      if (isPinnedRevision(v) && !KEEP_PINNED) continue;
      revision = v;
    }
    const pinned = revision !== undefined && isPinnedRevision(revision);
    const positional = args.filter((a) => !a.kw && !a.star);
    // PeftModel.from_pretrained(model, model_id): the adapter id is the second argument
    const peft = t.v === 'from_pretrained' && /^PeftModel/.test(chain[chain.length - 2] ?? '');
    const repoArg = (peft ? kw('model_id') : spec.repoKw.map(kw).find(Boolean)) ?? positional[peft ? 1 : spec.repoPos];
    if (!repoArg) continue; // pipeline("task") with its default model, or a call we cannot read
    let repo = literal(repoArg);
    if (repo === undefined) {
      const r = idSource ? idSource(repoArg, k) : undefined;
      if (r) { repo = r.value; via = r.via; }
    }
    const api = chain.join('.');
    let trust: boolean | undefined;
    if (KEEP_PINNED && t.v !== 'hf_hub_download' && t.v !== 'snapshot_download') {
      const tk = kw('trust_remote_code');
      const mk = wrapper ? kw('model_kwargs') : undefined;
      if (tk) trust = !(tk.toks.length === 1 && tk.toks[0].t === 'name' && tk.toks[0].v === 'False');
      else if (mk) trust = mk.toks[0]?.t === 'op' && mk.toks[0].v === '{' ? mk.toks.some((x) => x.t === 'str' && x.v === 'trust_remote_code') : undefined;
      else trust = false;
    }
    const repoType = spec.repoType === 'dataset' || (kw('repo_type') && literal(kw('repo_type')) === 'dataset') ? 'dataset' : 'model';
    const line = lineOf(firstLine);
    if (repo === undefined) {
      if (!resolvesHf) continue; // Bandit's qualname rule: an unresolved receiver with a variable id is not judged
      if (localExpr(repoArg)) continue;
      if (pinned) continue;
      hits.push({ rule: revision ? 'pin/hf-floating-revision' : 'pin/hf-unpinned-dynamic', path, line, api, repoType, revision, syntax: 'python' });
      continue;
    }
    if (looksLocal(repo) || !HUB_ID.test(repo)) continue;
    // load_dataset("csv"/"json"/...) builds from local files; Bandit flags it, but it downloads nothing pinnable.
    if (t.v === 'load_dataset' && BUILDERS.has(repo)) continue;
    hits.push({ rule: revision ? 'pin/hf-floating-revision' : 'pin/hf-unpinned', path, line, api, repo, repoType, revision, syntax: 'python', ...(pinned ? { pinned } : {}), ...(via ? { via } : {}), ...(wrapper ? { wrapper: true } : {}), ...(KEEP_PINNED && peft ? { adapter: true } : {}), ...(trust !== undefined ? { trustRemoteCode: trust } : {}), ...(KEEP_PINNED && (kw('code_revision') || lines.slice(firstLine - 1, lastLine).some((l) => /code_revision/.test(l))) ? { codeRevision: true } : {}) });
  }
  return hits;
}

/**
 * An expression that names a directory: `os.path.join(...)`, `Path(...)`,
 * `x / "unet"`, or a name like `input_dir` / `checkpoint_path` / `ckpt`.
 * Bandit judges these like any other variable; a training script's resume
 * hook passes one on every save, so here they are read as local.
 */
function localExpr(a: Arg): boolean {
  const names = a.toks.filter((t) => t.t === 'name').map((t) => t.v);
  if (a.toks.some((t) => t.t === 'op' && t.v === '/')) return true;
  if (names[0] === 'os' && names[1] === 'path') return true;
  if (['Path', 'PurePath', 'join', 'str'].includes(names[0]) && a.toks[1]?.t === 'op' && a.toks[1].v === '(') return true;
  const simple = a.toks.every((t) => t.t === 'name' || (t.t === 'op' && t.v === '.'));
  const last = names[names.length - 1] ?? '';
  return simple && /(^|_)(dir|directory|folder|output_path|save_path|local_path|checkpoint_path|ckpt_path|checkpoint_dir)s?$/i.test(last);
}

/** `datasets` packaged builders: `load_dataset("json", data_files=...)` reads local files. */
const BUILDERS = new Set(['json', 'csv', 'parquet', 'text', 'arrow', 'imagefolder', 'audiofolder', 'videofolder', 'webdataset', 'pandas', 'sql', 'xml', 'generator']);

// ── Python launches (vLLM offline) ───────────────────────────────────────────

type PyValue = string | number | boolean | null | PyValue[] | { [k: string]: PyValue };

/** `name = <literal>` assignments outside any bracket, alone on their line, one value per name: strings, numbers, booleans and None. */
function pyScalars(toks: Tok[], starts: number[]): Map<string, PyValue> {
  const seen = new Map<string, PyValue | undefined>();
  let depth = 0;
  for (let k = 0; k < toks.length; k++) {
    const t = toks[k];
    if (t.t === 'op' && '([{'.includes(t.v)) depth++;
    else if (t.t === 'op' && ')]}'.includes(t.v)) depth = Math.max(0, depth - 1);
    if (depth || t.t !== 'name' || toks[k + 1]?.t !== 'op' || toks[k + 1].v !== '=') continue;
    if (k > 0 && toks[k - 1].t === 'op' && toks[k - 1].v === '.') continue;
    let j = k + 2;
    const neg = toks[j]?.t === 'op' && toks[j].v === '-';
    if (neg) j++;
    const v = toks[j];
    const after = toks[j + 1];
    const alone = !!v && (!after || lineAt(starts, after.at) !== lineAt(starts, v.at));
    let value: PyValue | undefined;
    if (alone && v.t === 'str' && v.v != null && !neg) value = v.v;
    else if (alone && v.t === 'num') { const n = Number(v.v.replace(/_/g, '')); value = Number.isFinite(n) ? (neg ? -n : n) : undefined; }
    else if (alone && v.t === 'name' && !neg && ['True', 'False', 'None'].includes(v.v)) value = v.v === 'True' ? true : v.v === 'False' ? false : null;
    if (!seen.has(t.v)) seen.set(t.v, value);
    else if (JSON.stringify(seen.get(t.v)) !== JSON.stringify(value)) seen.set(t.v, undefined);
  }
  const out = new Map<string, PyValue>();
  for (const [k, v] of seen) if (v !== undefined) out.set(k, v);
  return out;
}

/** A Python literal (or a name bound to one in this file) as a value; undefined when it is an expression. */
function pyValue(toks: Tok[], scalars: Map<string, PyValue>): PyValue | undefined {
  let i = 0;
  const op = (v: string) => toks[i]?.t === 'op' && toks[i].v === v;
  const parse = (): PyValue | undefined => {
    const t = toks[i];
    if (!t) return undefined;
    if (t.t === 'str') {
      let s = '';
      while (toks[i]?.t === 'str') { const x = toks[i] as Extract<Tok, { t: 'str' }>; if (x.v == null) return undefined; s += x.v; i++; }
      return s;
    }
    if (t.t === 'num') { i++; const n = Number(t.v.replace(/_/g, '')); return Number.isFinite(n) ? n : undefined; }
    if (op('-') && toks[i + 1]?.t === 'num') { i += 2; const n = Number((toks[i - 1] as Extract<Tok, { t: 'num' }>).v.replace(/_/g, '')); return Number.isFinite(n) ? -n : undefined; }
    if (t.t === 'name') {
      i++;
      if (t.v === 'True') return true;
      if (t.v === 'False') return false;
      if (t.v === 'None') return null;
      return scalars.has(t.v) ? scalars.get(t.v)! : undefined;
    }
    if (op('[') || op('(')) {
      const close = op('[') ? ']' : ')';
      i++;
      const out: PyValue[] = [];
      while (!op(close)) { const v = parse(); if (v === undefined) return undefined; out.push(v); if (op(',')) i++; else if (!op(close)) return undefined; }
      i++;
      return out;
    }
    if (op('{')) {
      i++;
      const out: Record<string, PyValue> = {};
      while (!op('}')) {
        const k = parse();
        if (typeof k !== 'string' || !op(':')) return undefined;
        i++;
        const v = parse();
        if (v === undefined) return undefined;
        out[k] = v;
        if (op(',')) i++; else if (!op('}')) return undefined;
      }
      i++;
      return out;
    }
    return undefined;
  };
  const v = parse();
  return i === toks.length ? v : undefined;
}

export interface PythonLaunch {
  /** 1-based line of the call. */
  line: number;
  /** The call, written as the `vllm serve` line that takes the same engine arguments. */
  words: string[];
  modelId: string;
  revision?: string;
  /** Environment the call runs under that the file sets itself (`os.environ["VLLM_USE_V1"] = "0"`). */
  env: Record<string, string>;
  /** Keyword arguments whose value is not a literal in this file (and `**kwargs`): not part of the check. */
  unresolved: string[];
}

/**
 * vLLM's offline launches in a Python file: `LLM(model=..., tensor_parallel_size=..., ...)`,
 * `vllm.LLM(...)`, and the `EngineArgs(...)` / `AsyncEngineArgs(...)` that
 * `LLMEngine.from_engine_args` / `AsyncLLMEngine.from_engine_args` take. The keyword
 * arguments are vLLM's engine arguments, the same ones `vllm serve` takes as flags, so each call
 * is written as that line (`tensor_parallel_size=6` -> `--tensor-parallel-size 6`) for serve-check.
 * A value held in a variable is read when the file assigns that variable one literal; anything
 * else is listed as unresolved rather than guessed. A call whose model is not a Hub id in this
 * file is not returned.
 */
export function pythonLaunchesIn(src: string): PythonLaunch[] {
  const toks = pyTokens(src);
  const imports = pyImports(toks);
  if (![...imports.values()].some(isVllmOrigin)) return [];
  const starts = lineStarts(src);
  const scalars = pyScalars(toks, starts);
  // os.environ["K"] = "v" / os.environ.setdefault("K", "v") outside a bracket, before the call.
  const envAt: Array<{ at: number; key: string; value: string }> = [];
  for (let k = 0; k + 4 < toks.length; k++) {
    if (nameOf(toks[k]) !== 'environ') continue;
    const a = toks[k + 1];
    const key = toks[k + 2];
    if (a?.t === 'op' && a.v === '[' && key?.t === 'str' && key.v && toks[k + 3]?.t === 'op' && toks[k + 3].v === ']' && toks[k + 4]?.t === 'op' && toks[k + 4].v === '=') {
      const v = pyValue([toks[k + 5]].filter(Boolean), scalars);
      if (typeof v === 'string' || typeof v === 'number') envAt.push({ at: toks[k].at, key: key.v, value: String(v) });
    } else if (a?.t === 'op' && a.v === '.' && nameOf(toks[k + 2]) === 'setdefault' && toks[k + 3]?.t === 'op' && toks[k + 3].v === '(') {
      const { args } = pyArgs(toks, k + 3);
      const kk = args[0] ? pyValue(args[0].toks, scalars) : undefined;
      const vv = args[1] ? pyValue(args[1].toks, scalars) : undefined;
      if (typeof kk === 'string' && (typeof vv === 'string' || typeof vv === 'number')) envAt.push({ at: toks[k].at, key: kk, value: String(vv) });
    }
  }
  const out: PythonLaunch[] = [];
  for (let k = 0; k < toks.length; k++) {
    const t = toks[k];
    if (t.t !== 'name' || !VLLM_CALLS[t.v] || toks[k + 1]?.t !== 'op' || toks[k + 1].v !== '(') continue;
    if (k > 0 && nameOf(toks[k - 1]) === 'def') continue;
    if (k > 0 && nameOf(toks[k - 1]) === 'class') continue;
    const chain: string[] = [t.v];
    let r = k - 1;
    while (r >= 1 && toks[r].t === 'op' && toks[r].v === '.' && nameOf(toks[r - 1]) !== undefined) { chain.unshift(nameOf(toks[r - 1])!); r -= 2; }
    if (r >= 0 && toks[r].t === 'op' && toks[r].v === '.') continue;
    if (!isVllmOrigin(imports.get(chain[0]))) continue;
    const { args } = pyArgs(toks, k + 1);
    const spec = VLLM_CALLS[t.v];
    const positional = args.filter((a) => !a.kw && !a.star);
    const modelArg = args.find((a) => a.kw === 'model') ?? (spec.repoPos >= 0 ? positional[spec.repoPos] : undefined);
    const model = modelArg ? pyValue(modelArg.toks, scalars) : undefined;
    if (typeof model !== 'string' || looksLocal(model) || !/^[A-Za-z0-9][\w.-]*\/[A-Za-z0-9][\w.-]*$/.test(model)) continue;
    const words = ['vllm', 'serve', model];
    const unresolved: string[] = [];
    let revision: string | undefined;
    for (const a of args) {
      if (a.star) { unresolved.push(`${a.star}${a.toks.map((x) => ('v' in x ? x.v : '')).join('')}`); continue; }
      if (!a.kw || a.kw === 'model') continue;
      const v = pyValue(a.toks, scalars);
      if (v === undefined) { unresolved.push(a.kw); continue; }
      const flag = `--${a.kw.replace(/_/g, '-')}`;
      if (v === null) continue;
      if (v === true) words.push(flag);
      else if (v === false) words.push(`--no-${a.kw.replace(/_/g, '-')}`);
      else if (typeof v === 'object') words.push(flag, JSON.stringify(v));
      else words.push(flag, String(v));
      if (a.kw === 'revision' && typeof v === 'string') revision = v;
    }
    const env: Record<string, string> = {};
    for (const e of envAt) if (e.at < t.at) env[e.key] = e.value;
    out.push({ line: lineAt(starts, t.at), words, modelId: model, ...(revision ? { revision } : {}), env, unresolved });
  }
  return out;
}

// ── Shell and launch files ───────────────────────────────────────────────────

/**
 * Commands of one logical shell line: words with quotes removed, split at
 * `;`, `&&`, `||`, `|`, `&` and parentheses outside quotes. A quoted string is
 * one word, so `echo "vllm serve may fail"` is not a launch; `bash -c "..."`
 * is read again as its own line. Docker's exec form (`CMD ["vllm", "serve", ...]`)
 * is read as the array it is.
 */
export function shellCommands(s: string): string[][] {
  const exec = /^\s*(?:CMD|ENTRYPOINT|RUN)\s*(\[.*\])\s*$/.exec(s);
  if (exec) { try { const arr = JSON.parse(exec[1]); if (Array.isArray(arr) && arr.every((x) => typeof x === 'string')) return [arr]; } catch { /* not JSON: read as shell */ } }
  const flow = yamlExecArray(s);
  if (flow) return [flow];
  const cmds: string[][] = [];
  let cur: string[] = [];
  let word = '';
  let inWord = false;
  const endWord = () => { if (inWord) cur.push(word); word = ''; inWord = false; };
  const endCmd = () => { endWord(); if (cur.length) cmds.push(cur); cur = []; };
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (c === '"' || c === "'") {
      const j = s.indexOf(c, i + 1);
      const end = j < 0 ? s.length : j;
      word += s.slice(i + 1, end);
      inWord = true;
      i = end;
      continue;
    }
    if (c === '\\' && i + 1 < s.length) { word += s[++i]; inWord = true; continue; }
    if (/\s/.test(c)) { endWord(); continue; }
    if (';&|()'.includes(c)) { endCmd(); continue; }
    word += c;
    inWord = true;
  }
  endCmd();
  // `bash -c "vllm serve ..."`: the string is a command line of its own
  const nested: string[][] = [];
  for (const cmd of cmds) {
    const k = cmd.indexOf('-c');
    if (k > 0 && /(^|\/)(ba|z)?sh$/.test(cmd[k - 1]) && cmd[k + 1]) nested.push(...shellCommands(cmd[k + 1]));
  }
  return [...cmds, ...nested];
}

/**
 * A YAML key holding a flow sequence of strings, the way compose files and Kubernetes manifests
 * write a container command (`command: ["trtllm-serve", "meta-llama/Llama-3.1-8B-Instruct"]`):
 * the words it lists. Anything that is not a JSON array of strings is null.
 */
export function yamlExecArray(s: string): string[] | null {
  const m = /^\s*(?:-\s+)?[A-Za-z_][\w.-]*\s*:\s*(\[.*\])\s*$/.exec(s);
  if (!m) return null;
  try { const a = JSON.parse(m[1]); return Array.isArray(a) && a.length > 0 && a.every((x) => typeof x === 'string') ? a : null; } catch { return null; }
}

/**
 * A Hub model addressed the way Ollama takes one: `hf.co/<org>/<repo>[:<tag>]` (or `huggingface.co/`).
 * The tag is a GGUF quantization or a file name (huggingface.co/docs/hub/en/ollama); it is never a commit.
 */
export function ollamaHubRef(s: string): { repo: string; tag?: string } | null {
  const m = /^(?:https?:\/\/)?(?:hf\.co|huggingface\.co)\/([A-Za-z0-9][\w.-]*\/[A-Za-z0-9][\w.-]*)(?::([\w.-]+))?$/.exec(s);
  return m ? { repo: m[1], ...(m[2] ? { tag: m[2] } : {}) } : null;
}

/** `ollama run|pull hf.co/<org>/<repo>[:<tag>]` among the words of one command. */
function ollamaPullOf(words: string[]): { verb: string; repo: string; tag?: string } | null {
  for (let i = 0; i + 2 < words.length; i++) {
    if (!(words[i] === 'ollama' || words[i].endsWith('/ollama')) || !/^(run|pull)$/.test(words[i + 1])) continue;
    const ref = ollamaHubRef(words[i + 2]);
    if (ref) return { verb: words[i + 1], ...ref };
  }
  return null;
}

/** TensorRT-LLM's server subcommands that are not `serve`; they take no model to scan here. */
const TRTLLM_OTHER_SUBCOMMANDS = new Set(['disaggregated', 'disaggregated_mpi_worker', 'embeddings', 'mm_embedding_serve', 'rerank', 'mooncake_master', 'mooncake_pool_report']);

interface Logical { text: string; raw: string; line: number }

/** Join `\` continuations; `#` comment lines dropped. */
function logicalLines(src: string): Logical[] {
  const raw = src.split(/\r?\n/);
  const out: Logical[] = [];
  const clean = (l: string) => l.replace(/(^|\s)#.*$/, '');
  for (let i = 0; i < raw.length; i++) {
    if (/^\s*#/.test(raw[i])) continue;
    const start = i;
    let text = clean(raw[i]);
    let whole = raw[i];
    // a comment line inside a continuation is dropped, as Docker and the shell drop it
    while (/\\\s*$/.test(text) && i + 1 < raw.length) {
      i++;
      whole += `\n${raw[i]}`;
      if (/^\s*#/.test(raw[i])) { text = text.replace(/\\\s*$/, ' \\'); continue; }
      text = text.replace(/\\\s*$/, ' ') + clean(raw[i]);
    }
    out.push({ text, raw: whole, line: start + 1 });
  }
  return out;
}

function flagValue(words: string[], names: string[]): { present: boolean; value?: string } {
  for (let i = 0; i < words.length; i++) {
    for (const n of names) {
      if (words[i] === n) return { present: true, value: words[i + 1] };
      if (words[i].startsWith(`${n}=`)) return { present: true, value: words[i].slice(n.length + 1) };
    }
  }
  return { present: false };
}

/** Every value of a flag that takes several (`--lora-modules a=x b=y`), in either spelling. */
function flagValues(words: string[], name: string): string[] {
  const out: string[] = [];
  for (let i = 0; i < words.length; i++) {
    if (words[i].startsWith(`${name}=`)) out.push(words[i].slice(name.length + 1));
    else if (words[i] === name) for (let j = i + 1; j < words.length && !words[j].startsWith('--'); j++) out.push(words[j]);
  }
  return out;
}

/** One launch: which engine, where the model and revision are. */
function launchOf(words: string[]): { api: string; model?: string; rest: string[]; repoType: 'model' | 'dataset'; revFlags?: string[] } | null {
  for (let i = 0; i < words.length; i++) {
    const w = words[i];
    const nx = words[i + 1];
    if ((w === 'vllm' || w.endsWith('/vllm')) && nx === 'serve') {
      const rest = words.slice(i + 2);
      const pos = rest[0] && !rest[0].startsWith('-') ? rest[0] : undefined;
      return { api: 'vllm serve', model: pos ?? flagValue(rest, ['--model']).value, rest, repoType: 'model' };
    }
    if (w === '-m' && nx && /^(vllm\.entrypoints\.(openai\.)?api_server|sglang\.launch_server)$/.test(nx)) {
      const rest = words.slice(i + 2);
      return { api: `python -m ${nx}`, model: flagValue(rest, ['--model', '--model-path']).value, rest, repoType: 'model' };
    }
    // TensorRT-LLM: `trtllm-serve [serve] <model>`, where the model is a Hub id or a local checkpoint, and
    // `--hf_revision` (alias `--revision`) takes "branch name, tag name, or commit id"
    // (nvidia.github.io/TensorRT-LLM/commands/trtllm-serve/trtllm-serve.html).
    if (w === 'trtllm-serve' || w.endsWith('/trtllm-serve')) {
      let rest = words.slice(i + 1);
      if (rest[0] === 'serve') rest = rest.slice(1);
      else if (rest[0] && TRTLLM_OTHER_SUBCOMMANDS.has(rest[0])) return null;
      const pos = rest[0] && !rest[0].startsWith('-') ? rest[0] : undefined;
      return { api: 'trtllm-serve', model: pos, rest, repoType: 'model', revFlags: ['--hf_revision', '--revision'] };
    }
    if ((w === 'huggingface-cli' || w === 'hf') && nx === 'download') {
      const rest = words.slice(i + 2);
      const pos = rest.find((x, j) => !x.startsWith('-') && !(j > 0 && /^--(repo-type|revision|local-dir|cache-dir|include|exclude|token)$/.test(rest[j - 1])));
      const rt = flagValue(rest, ['--repo-type']).value;
      return { api: `${w} download`, model: pos, rest, repoType: rt === 'dataset' ? 'dataset' : 'model' };
    }
  }
  return null;
}

export function scanShell(src: string, path: string, lineOf: (l: number) => number = (l) => l): PinHit[] {
  const hits: PinHit[] = [];
  const lls = logicalLines(src);
  for (let k = 0; k < lls.length; k++) {
    const ll = lls[k];
    if (/#\s*nosec\b/.test(ll.raw)) continue;
    // A Kubernetes container writes the command and its arguments as two keys: `command: [...]` then `args: [...]`.
    const flow = yamlExecArray(ll.text);
    const args = flow && /^\s*-?\s*args\s*:/.test(lls[k + 1]?.text ?? '') ? yamlExecArray(lls[k + 1].text) : null;
    for (const words of flow && args ? [[...flow, ...args]] : shellCommands(ll.text)) {
      // Ollama pulls a Hub GGUF by `hf.co/<org>/<repo>[:<tag>]`; the reference has no place for a commit.
      const ol = ollamaPullOf(words);
      if (ol) {
        hits.push({ rule: 'pin/hf-unpinned', path, line: lineOf(ll.line), api: `ollama ${ol.verb}`, repo: ol.repo, repoType: 'model', syntax: 'shell', pinHint: 'ollama', trustRemoteCode: false });
        continue;
      }
      const L = launchOf(words);
      if (KEEP_PINNED && L && L.repoType === 'model' && !L.api.endsWith('download')) {
        // Adapters given to the server: vLLM `--lora-modules name=id`, SGLang `--lora-paths name=id` (or a bare id).
        const served = L.model && !L.model.startsWith('$') && !looksLocal(L.model) && HUB_ID.test(L.model) ? L.model : undefined;
        for (const flag of ['--lora-modules', '--lora-paths']) {
          for (const v of flagValues(L.rest, flag)) {
            let id = v.includes('=') ? v.slice(v.indexOf('=') + 1) : v;
            if (v.startsWith('{')) { try { id = String((JSON.parse(v) as { path?: unknown }).path ?? ''); } catch { id = ''; } }
            if (!id.includes('/') || looksLocal(id) || !HUB_ID.test(id)) continue;
            hits.push({ rule: 'pin/hf-unpinned', path, line: lineOf(ll.line), api: `${L.api} ${flag}`, repo: id, repoType: 'model', syntax: 'shell', adapter: true, trustRemoteCode: false, ...(served ? { servedBase: served } : {}) });
          }
        }
      }
      if (!L || !L.model) continue;
      const rev = flagValue(L.rest, L.revFlags ?? ['--revision']);
      const pinned = rev.present && rev.value !== undefined && isPinnedRevision(rev.value);
      if (rev.present && (rev.value === undefined || rev.value.startsWith('$') || (pinned && !KEEP_PINNED))) continue;
      const line = lineOf(ll.line);
      const revision = rev.present ? rev.value : undefined;
      if (L.model.startsWith('$') || /[{}]/.test(L.model)) {
        if (pinned) continue;
        hits.push({ rule: revision ? 'pin/hf-floating-revision' : 'pin/hf-unpinned-dynamic', path, line, api: L.api, repoType: L.repoType, revision, syntax: 'shell' });
        continue;
      }
      if (looksLocal(L.model) || !HUB_ID.test(L.model)) continue;
      hits.push({ rule: revision ? 'pin/hf-floating-revision' : 'pin/hf-unpinned', path, line, api: L.api, repo: L.model, repoType: L.repoType, revision, syntax: 'shell', ...(pinned ? { pinned } : {}), ...(KEEP_PINNED && flagValue(L.rest, ['--code-revision']).present ? { codeRevision: true } : {}) });
    }
  }
  return hits;
}

/**
 * An Ollama Modelfile: `FROM hf.co/<org>/<repo>[:<tag>]` builds the model from the Hub GGUF, the way
 * `ollama pull` does (github.com/ollama/ollama/blob/main/docs/modelfile.mdx). A `FROM` naming a local
 * file or an Ollama library model is not a Hub download.
 */
export function scanModelfile(src: string, path: string): PinHit[] {
  const hits: PinHit[] = [];
  src.split(/\r?\n/).forEach((l, i) => {
    if (/^\s*#/.test(l) || /#\s*nosec\b/.test(l)) return;
    const m = /^\s*FROM\s+(\S+)\s*$/i.exec(l);
    const ref = m ? ollamaHubRef(m[1]) : null;
    if (ref) hits.push({ rule: 'pin/hf-unpinned', path, line: i + 1, api: 'Modelfile FROM', repo: ref.repo, repoType: 'model', syntax: 'shell', pinHint: 'ollama', trustRemoteCode: false });
  });
  return hits;
}

/**
 * NVIDIA NIM takes a Hub model as `hf://<org>/<repo>` in NIM_MODEL_PATH (NIM 2.x, the model-free NIM)
 * or NIM_MODEL_NAME (1.x, the multi-LLM container); neither documents a revision for hf://
 * (docs.nvidia.com/nim/large-language-models/latest/configuration.html). Read in every spelling an
 * env var takes in a script, a compose file or a manifest: `-e K=V`, `K=V`, `K: V`, `- name: K` / `value: V`.
 */
export function scanNimModels(src: string, path: string, syntax: PinSyntax): PinHit[] {
  const lines = src.split(/\r?\n/);
  const hits: PinHit[] = [];
  const REPO = '([A-Za-z0-9][\\w.-]*\\/[A-Za-z0-9][\\w.-]*)';
  const inline = new RegExp(`\\b(NIM_MODEL_(?:NAME|PATH))["']?\\s*[=:]\\s*["']?hf:\\/\\/${REPO}`, 'g');
  const push = (line: number, key: string, repo: string) => {
    if (looksLocal(repo) || !HUB_ID.test(repo)) return;
    hits.push({ rule: 'pin/hf-unpinned', path, line, api: `env ${key}`, repo, repoType: 'model', syntax, via: 'env', pinHint: 'nim' });
  };
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    if (/^\s*#/.test(l) || /#\s*nosec\b/.test(l) || /\{\{|\$\{/.test(l)) continue;
    for (const m of l.matchAll(inline)) push(i + 1, m[1], m[2]);
    const name = /^\s*-\s+name\s*:\s*["']?(NIM_MODEL_(?:NAME|PATH))["']?\s*$/.exec(l);
    const value = name ? new RegExp(`^\\s*value\\s*:\\s*["']?hf:\\/\\/${REPO}`).exec(lines[i + 1] ?? '') : null;
    if (name && value) push(i + 2, name[1], value[1]);
  }
  return hits;
}

// ── YAML ─────────────────────────────────────────────────────────────────────

/** The keys the Renovate preset reads (same list, so a pinned key is one the preset moves). */
export const YAML_MODEL_KEYS = ['base_model', 'model_name_or_path', 'model_name', 'model_id', 'pretrained_model_name_or_path', 'model'];
/** LiteLLM / gateway prefixes: `openai/gpt-4o` names an API, not a Hub repo. */
/**
 * Keys a training config names a model under that the Renovate preset does not move: RL and distillation
 * configs (TRL, OpenRLHF, verl) name the policy, reference, reward and teacher this way, and `model_path` is
 * as often a local directory as a Hub id. Read like the JSON configs (`CONFIG_MODEL_KEYS`): the hit is tagged
 * `via: 'config'`, so `neurarch scan` drops a value the Hub does not answer for instead of reporting
 * `outputs/run1` as an unreadable model. Until 2026-12 these were read in JSON and not in YAML, so
 * `model_path: Qwen/Qwen2.5-7B` in a YAML job file gave the gate nothing to check and it said ADMIT.
 */
const YAML_CONFIG_KEYS = [...CONFIG_MODEL_KEYS].filter((k) => !YAML_MODEL_KEYS.includes(k));
const API_PREFIXES = new Set(['openai', 'anthropic', 'azure', 'azure_ai', 'bedrock', 'vertex_ai', 'gemini', 'groq', 'together_ai', 'ollama', 'ollama_chat', 'openrouter', 'mistral', 'cohere', 'deepseek', 'fireworks_ai', 'replicate', 'perplexity', 'xai', 'huggingface', 'sagemaker', 'watsonx', 'cloudflare', 'voyage', 'hosted_vllm', 'text-completion-openai', 'databricks', 'nvidia_nim', 'cerebras', 'sambanova', 'lm_studio']);
const YAML_LINE = /^(\s*)(-\s+)?([A-Za-z_][\w.-]*)\s*:\s*(.*?)\s*$/;

// `&name value` is a YAML anchor in front of the value, not part of it.
const unquote = (v: string) => v.replace(/\s+#.*$/, '').replace(/^&[\w-]+\s+/, '').replace(/^(["'])(.*)\1$/, '$2');

export function scanYaml(src: string, path: string): PinHit[] {
  if (/^\s*litellm_params\s*:/m.test(src)) return scanShell(src, path); // a gateway config: model keys name APIs
  const lines = src.split(/\r?\n/);
  const parsed = lines.map((l) => {
    if (/^\s*(#|$)/.test(l)) return null;
    const m = YAML_LINE.exec(l);
    if (!m) return { col: l.search(/\S/), dash: false, key: undefined as string | undefined, value: '' };
    const col = m[1].length + (m[2]?.length ?? 0);
    return { col, dash: !!m[2], key: m[3], value: m[4] };
  });
  const hits: PinHit[] = [];
  for (let i = 0; i < lines.length; i++) {
    const p = parsed[i];
    if (!p?.key || !(YAML_MODEL_KEYS.includes(p.key) || YAML_CONFIG_KEYS.includes(p.key))) continue;
    const viaConfig = !YAML_MODEL_KEYS.includes(p.key);
    if (/#\s*nosec\b/.test(lines[i])) continue;
    const value = unquote(p.value);
    if (!value || !value.includes('/') || /[${}]/.test(value) || looksLocal(value) || !HUB_ID.test(value)) continue;
    if (API_PREFIXES.has(value.split('/')[0].toLowerCase())) continue;
    // siblings: same column, inside this mapping
    const sib: Array<{ key: string; value: string }> = [];
    for (let j = i + 1; j < lines.length; j++) {
      const q = parsed[j];
      if (!q) continue;
      if (q.col < p.col || (q.dash && q.col <= p.col)) break;
      if (q.col === p.col && q.key) sib.push({ key: q.key, value: q.value });
    }
    if (!p.dash) {
      for (let j = i - 1; j >= 0; j--) {
        const q = parsed[j];
        if (!q) continue;
        if (q.col < p.col) break;
        if (q.col === p.col && q.key) { sib.push({ key: q.key, value: q.value }); if (q.dash) break; }
      }
    }
    const rev = sib.find((s) => /revision/i.test(s.key) && !/tokenizer|code/i.test(s.key));
    let revision: string | undefined;
    if (rev) {
      const v = unquote(rev.value);
      if (!v || /[${}]/.test(v) || (isPinnedRevision(v) && !KEEP_PINNED)) continue;
      revision = v;
    }
    const pinned = revision !== undefined && isPinnedRevision(revision);
    hits.push({ rule: revision ? 'pin/hf-floating-revision' : 'pin/hf-unpinned', path, line: i + 1, api: `${p.key}:`, repo: value, repoType: 'model', revision, syntax: 'yaml', ...(viaConfig ? { via: 'config' as const } : {}), ...(pinned ? { pinned } : {}) });
  }
  // `run: |` blocks (SkyPilot, CI) carry shell commands.
  return [...hits, ...scanShell(src, path)];
}

// ── Deployment manifests ─────────────────────────────────────────────────────

/** Keys that hold a Hub id in a serving manifest and nowhere else: Ray Serve LLM, the vLLM production stack, model catalogues. */
const MANIFEST_MODEL_KEYS: Record<string, ManifestPinHint> = { model_source: 'ray-serve', modelURL: 'vllm-stack', hfModelId: 'manifest', hf_model_id: 'manifest', modelID: 'manifest', modelId: 'manifest' };
const HF_URI = /hf:\/\/([A-Za-z0-9][\w.-]*\/[A-Za-z0-9][\w.-]*)(?:[:@]([\w.-]+))?/g;
const MODEL_FLAG = /--(model[_-]id|model[_-]path|model[_-]name[_-]or[_-]path|model)(?:=|\s+|["']\s*,\s*["'])["']?([A-Za-z0-9][\w.-]*\/[A-Za-z0-9][\w.-]*)(?=["'\s,\]]|$)/g;
const REVISION_FLAG = /--(?:model[_-])?revision(?:=|\s+|["']\s*,\s*["'])["']?([\w.-]+)/;
const TRUST_FLAG = /--trust[_-]remote[_-]code\b(?!\s*=\s*["']?false)/i;

/**
 * Models a deployment manifest names in ways the calls above do not cover.
 * Measured on 214 public manifests on 2026-11-25: of the 161 that name a Hub
 * model, the scan read 28. Almost all of the rest use one of four spellings:
 *
 *   an `hf://owner/model[:revision]` address (KServe `storageUri`, KServe
 *   LLMInferenceService `model.uri`, llm-d `modelArtifacts.uri`);
 *   a flag inside a YAML list or a split launch (`- --model_id=owner/model`
 *   for the KServe Hugging Face runtime; `command: --model-path owner/model`
 *   under an `entrypoint:` that names the server);
 *   `model_source:` (Ray Serve LLM);
 *   `modelURL:` (the vLLM production stack's Helm values).
 *
 * Read by `scanModelRefs`; pin-check (`scanPins`) also reads the unpinned
 * hf:// addresses, which only ever name a download. A templated value (`{{ ... }}`, `${...}`) is not a literal and is skipped.
 */
export function scanManifestModels(src: string, path: string): PinHit[] {
  const lines = src.split(/\r?\n/);
  const hits: PinHit[] = [];
  const bare = (l: string) => l.replace(/\s+#.*$/, '');
  const templated = (s: string) => /\{\{|\$\{|\$\(/.test(s);
  const indent = (l: string) => l.search(/\S/);
  /** Lines of the YAML block a line belongs to: its neighbours down to the indent of the key that opens the list or scalar. */
  const blockAround = (i: number): string => {
    const col = indent(lines[i]);
    let a = i;
    while (a > 0 && (lines[a - 1].trim() === '' || indent(lines[a - 1]) >= col || /^\s*#/.test(lines[a - 1]))) a--;
    // The key that opens the list, and one line before it: a compose file puts `entrypoint:` right above `command:`.
    a = Math.max(0, a - 2);
    let b = i;
    while (b + 1 < lines.length && (lines[b + 1].trim() === '' || indent(lines[b + 1]) >= col || /^\s*#/.test(lines[b + 1]))) b++;
    return lines.slice(a, b + 1).filter((l) => !/^\s*#/.test(l)).map(bare).join('\n');
  };
  /** Under a `dataset:` key the address names a dataset, not a model. */
  const underDataset = (i: number): boolean => {
    let col = indent(lines[i]);
    for (let j = i - 1; j >= 0 && col > 0; j--) {
      const l = lines[j];
      if (!l.trim() || /^\s*#/.test(l)) continue;
      const c = indent(l);
      if (c < col) { if (/^\s*-?\s*datasets?\s*:/.test(l)) return true; col = c; }
    }
    return false;
  };
  const push = (i: number, api: string, repo: string, rev: string | undefined, hint: ManifestPinHint, extra: Partial<PinHit> = {}) => {
    // No gateway-prefix filter here: an hf:// address, a serving flag and these keys only ever name a Hub repository,
    // and `openai/gpt-oss-120b` is one.
    if (looksLocal(repo) || !HUB_ID.test(repo)) return;
    const pinned = rev !== undefined && isPinnedRevision(rev);
    hits.push({ rule: rev ? 'pin/hf-floating-revision' : 'pin/hf-unpinned', path, line: i + 1, api, repo, repoType: 'model', revision: rev, syntax: 'yaml', pinHint: hint, ...(pinned ? { pinned } : {}), ...extra });
  };
  // The document a line belongs to (`---` separated), for the kind it declares.
  const docStart: number[] = [];
  for (let i = 0, d = 0; i < lines.length; i++) { if (/^---\s*$/.test(lines[i])) d = i + 1; docStart[i] = d; }
  const docOf = (i: number) => { const a = docStart[i]; let b = a; while (b < lines.length && !/^---\s*$/.test(lines[b])) b++; return lines.slice(a, b).join('\n'); };
  const kindOf = (i: number) => /^kind:\s*["']?(\w+)/m.exec(docOf(i))?.[1];
  for (let i = 0; i < lines.length; i++) {
    if (/^\s*#/.test(lines[i]) || /#\s*nosec\b/.test(lines[i])) continue;
    const line = bare(lines[i]);
    if (templated(line)) continue;
    const key = YAML_LINE.exec(line);
    const k = key?.[3];
    // AIBrix ModelAdapter / ModelClaim: artifactURL takes huggingface://owner/name (or hf://) and no revision.
    if (k === 'artifactURL') {
      const am = /^["']?(?:huggingface|hf):\/\/([A-Za-z0-9][\w.-]*\/[A-Za-z0-9][\w.-]*)\/?["']?$/.exec(key![4].trim());
      if (am) push(i, 'artifactURL: huggingface://', am[1], undefined, 'aibrix', kindOf(i) === 'ModelAdapter' ? { adapter: true } : {});
      continue;
    }
    for (const m of line.matchAll(HF_URI)) {
      // llm-d's ModelService (and its chart's modelArtifacts.uri) passes the hf:// path to vLLM as the model: the pin is --revision in the args.
      if (k === 'uri' && (kindOf(i) === 'ModelService' || /^\s*modelArtifacts\s*:/m.test(docOf(i)))) {
        // The args are a YAML list (`- --revision` then `- "<sha>"`): read them as words, not as lines.
        const rev = REVISION_FLAG.exec(docOf(i).split('\n').filter((l) => !/^\s*#/.test(l)).map((l) => bare(l).replace(/^\s*-\s+/, ' ')).join(' '))?.[1];
        push(i, 'modelArtifacts.uri: hf://', m[1], rev && !templated(rev) ? rev : undefined, 'llmd-modelservice');
        continue;
      }
      const hint: ManifestPinHint = k === 'storageUri' ? 'kserve-uri' : 'uri';
      push(i, `${k ?? 'uri'}: hf://`, m[1], m[2], hint, underDataset(i) ? { repoType: 'dataset' } : {});
    }
    // `command: ["vllm", "serve"]` with the model as the first item of `args:` (llm-d's modelservice chart renders
    // exactly this, examples/output-pd.yaml): the model is a positional word on another line, and so is --revision.
    const exec = k === 'command' ? yamlExecArray(line) : null;
    if (exec && exec.length === 2 && /(^|\/)vllm$/.test(exec[0]) && exec[1] === 'serve') {
      const col = indent(lines[i]);
      let j = i + 1;
      // Skip blanks, nested lines and sibling keys of the same container; a new list item at this column is another container.
      const isArgs = (l: string) => /^\s*args\s*:\s*$/.test(l);
      while (j < lines.length && (!lines[j].trim() || /^\s*#/.test(lines[j]) || indent(lines[j]) > col || (indent(lines[j]) === col && !/^\s*-/.test(lines[j]) && !isArgs(lines[j])))) j++;
      if (j < lines.length && indent(lines[j]) === col && isArgs(lines[j])) {
        const items: Array<{ v: string; line: number }> = [];
        for (let q = j + 1; q < lines.length; q++) {
          if (!lines[q].trim() || /^\s*#/.test(lines[q])) continue;
          const m = /^(\s*)-\s+(.*)$/.exec(bare(lines[q]));
          if (!m || m[1].length < col) break;
          items.push({ v: unquote(m[2].trim()), line: q });
        }
        const first = items[0];
        if (first && first.v.includes('/') && !first.v.startsWith('-') && !templated(first.v)) {
          const rev = REVISION_FLAG.exec(items.map((x) => x.v).join(' '))?.[1];
          push(first.line, 'vllm serve', first.v, rev && !templated(rev) ? rev : undefined, 'engine-arg');
        }
      }
    }
    // NVIDIA NIM operator NIMCache: spec.source.hf { endpoint, namespace, modelName, revision } (HuggingFaceHubSource).
    if (k === 'hf' && !key![4].trim() && kindOf(i) === 'NIMCache') {
      const col = indent(lines[i]);
      const sib: Record<string, string> = {};
      let childCol = -1;
      for (let j = i + 1; j < lines.length && (lines[j].trim() === '' || /^\s*#/.test(lines[j]) || indent(lines[j]) > col); j++) {
        if (!lines[j].trim() || /^\s*#/.test(lines[j])) continue;
        if (childCol < 0) childCol = indent(lines[j]);
        const q = YAML_LINE.exec(bare(lines[j]));
        if (q && indent(lines[j]) === childCol) sib[q[3]] = unquote(q[4]);
      }
      const endpoint = sib.endpoint ?? '';
      if (sib.namespace && sib.modelName && /^https?:\/\/(www\.)?huggingface\.co\/?$/.test(endpoint)) {
        const rev = sib.revision && !templated(sib.revision) ? sib.revision : undefined;
        const at = lines.findIndex((l, j) => j > i && /^\s*modelName\s*:/.test(l));
        push(at >= 0 ? at : i, 'NIMCache spec.source.hf', `${sib.namespace}/${sib.modelName}`, rev, 'nimcache');
      }
    }
    for (const m of line.matchAll(MODEL_FLAG)) {
      const block = blockAround(i);
      const rev = REVISION_FLAG.exec(block)?.[1];
      const kserve = /model[_-]id/.test(m[1]) && /--model_name\b|modelFormat|huggingface/i.test(`${block}\n${src.slice(0, 4000)}`);
      push(i, `--${m[1]}`, m[2], rev && !templated(rev) ? rev : undefined, kserve ? 'kserve-arg' : 'engine-arg', { trustRemoteCode: TRUST_FLAG.test(block) });
    }
    const hint = key && MANIFEST_MODEL_KEYS[key[3]];
    if (hint) {
      const value = unquote(key[4]);
      if (value.includes('/') && !value.includes('://')) push(i, `${key[3]}:`, value, undefined, hint);
    }
  }
  return hits;
}

/** A model held as an OCI artifact or image, where a manifest names it. */
export interface OciModelRef {
  line: number;
  /** How the manifest names it: `storageUri: kit://`, `csi modelRef`, `NIMService image`. */
  api: string;
  ref: string;
  /** The `sha256:` digest, when the reference carries one. */
  digest: string | null;
  /** False when the field cannot carry a digest (the NIM operator writes repository:tag). */
  pinnable: boolean;
}

/**
 * Models a manifest names as OCI references, which pin by digest and never by tag: a KitOps ModelKit
 * (`kit://`, KitOps' KServe storage container) or a KServe modelcar (`oci://`) in a storage URI, a
 * ModelPack artifact mounted through its CSI driver (`driver: model.csi.modelpack.org`,
 * `volumeAttributes.modelRef`, ModelPack docs/getting-started.md), the NIM operator's NIMCache
 * `modelPuller` and NIMService `image` (repository plus tag, which the operator joins as
 * repository:tag, so it cannot take a digest).
 */
export function scanOciModelRefs(src: string): OciModelRef[] {
  const lines = src.split(/\r?\n/);
  const out: OciModelRef[] = [];
  const digestOf = (r: string) => /@(sha256:[0-9a-f]{64})$/i.exec(r)?.[1] ?? null;
  const bare = (l: string) => l.replace(/\s+#.*$/, '');
  // The key that opens the mapping a line sits in: `ngc` for an NGC source's modelPuller (the model is in that image);
  // a Hugging Face source's modelPuller is only the download tool.
  const parentKey = (i: number): string | undefined => {
    const col = lines[i].search(/\S/);
    for (let j = i - 1; j >= 0; j--) {
      if (!lines[j].trim() || /^\s*#/.test(lines[j])) continue;
      if (lines[j].search(/\S/) < col) return YAML_LINE.exec(bare(lines[j]))?.[3];
    }
    return undefined;
  };
  let kind = '';
  for (let i = 0; i < lines.length; i++) {
    const l = bare(lines[i]);
    if (/^---\s*$/.test(l)) { kind = ''; continue; }
    const km = /^kind:\s*["']?(\w+)/.exec(l);
    if (km) kind = km[1];
    if (/^\s*#/.test(lines[i]) || /\{\{|\$\{/.test(l)) continue;
    const key = YAML_LINE.exec(l);
    if (!key) continue;
    const v = unquote(key[4]);
    const k = key[3];
    const uri = /^(oci|kit):\/\/(\S+)$/.exec(v);
    if (uri && (k === 'storageUri' || k === 'uri')) out.push({ line: i + 1, api: `${k}: ${uri[1]}://`, ref: `${uri[1]}://${uri[2]}`, digest: digestOf(uri[2]), pinnable: true });
    else if (k === 'modelRef' && v && /model\.csi\.modelpack\.org/.test(lines.slice(Math.max(0, i - 6), i).join('\n'))) out.push({ line: i + 1, api: 'ModelPack csi modelRef', ref: v, digest: digestOf(v), pinnable: true });
    else if (k === 'modelPuller' && kind === 'NIMCache' && v && parentKey(i) === 'ngc') out.push({ line: i + 1, api: 'NIMCache modelPuller', ref: v, digest: digestOf(v), pinnable: true });
    else if (k === 'repository' && kind === 'NIMService' && v && /^\s*image\s*:\s*$/.test(bare(lines[i - 1] ?? '')) ) {
      const tag = lines.slice(i + 1, i + 6).map((x) => /^\s*tag\s*:\s*(.+)$/.exec(bare(x))?.[1]).find(Boolean);
      out.push({ line: i + 1, api: 'NIMService image', ref: `${v}:${tag ? unquote(tag) : ''}`, digest: null, pinnable: false });
    }
  }
  return out;
}

export const OLLAMA_HUB_DOC = 'https://huggingface.co/docs/hub/en/ollama';
export const OLLAMA_IMPORT_DOC = 'https://github.com/ollama/ollama/blob/main/docs/import.mdx';
export const NIM_CONFIG_DOC = 'https://docs.nvidia.com/nim/large-language-models/latest/configuration.html';

/** How a manifest of this kind takes a commit, written so it can be pasted. */
export function manifestPinFix(hint: ManifestPinHint, id: string, sha: string): string {
  switch (hint) {
    case 'kserve-uri': return `storageUri: hf://${id}:${sha} (KServe reads hf://owner/model[:revision])`;
    case 'uri': return `hf://${id}:${sha} where the chart passes the address to KServe's storage initializer; otherwise download that commit to a volume (hf download ${id} --revision ${sha}) and point the chart at the volume`;
    case 'kserve-arg': return `- --model_revision=${sha} next to --model_id (the KServe Hugging Face runtime's flag)`;
    case 'engine-arg': return `--revision ${sha} in the same argument list`;
    case 'ray-serve': return `revision: ${sha} under engine_kwargs of this llm_config (Ray Serve passes engine_kwargs to vLLM)`;
    case 'vllm-stack': return `"--revision", "${sha}" in this model's vllmConfig.extraArgs`;
    case 'manifest': return `state commit ${sha} where this format takes a revision; if it takes none, download that commit to a volume (hf download ${id} --revision ${sha}) and serve from the volume`;
    case 'ollama': return `Ollama's hf.co/${id} reference has no place for a commit (the tag after the colon picks a quantization or a file: ${OLLAMA_HUB_DOC}), so it pulls what the repository has that day. To hold one revision, download the GGUF at a commit (hf download ${id} <file>.gguf --revision ${sha} --local-dir <dir>), write a Modelfile with FROM <dir>/<file>.gguf, and build it with ollama create <name> (${OLLAMA_IMPORT_DOC})`;
    case 'aibrix': return `AIBrix's artifactURL has no place for a commit (pkg/controller/modeladapter/utils.go reads the whole huggingface:// path as the repository id), so every load takes what ${id} has on main. To hold one commit, copy it (hf download ${id} --revision ${sha} --local-dir <dir>) to s3:// or a volume and point artifactURL there`;
    case 'nimcache': return `revision: ${sha} under spec.source.hf of this NIMCache (the NIM operator's HuggingFaceHubSource takes a commit, a branch or a tag)`;
    case 'llmd-modelservice': return `--revision ${sha} in the decode (and prefill) container's args: llm-d passes the hf:// path to vLLM as the model and takes no revision in the URI`;
    case 'nim': return `NIM's hf:// source has no documented revision, so the container loads what ${id} has on main when it starts. To hold one commit, download it (hf download ${id} --revision ${sha} --local-dir <dir>) and point NIM_MODEL_PATH (NIM_MODEL_NAME before NIM 2.0) at that directory, which both accept (${NIM_CONFIG_DOC})`;
  }
}

// ── Deploy environment ──────────────────────────────────────────────────────

/**
 * Serving images take the model from an environment variable (TGI and TEI
 * read `MODEL_ID` and `REVISION`), so a Kubernetes manifest, a compose file or
 * a Dockerfile pins a model without any of the calls above. `scanModelRefs`
 * only: these pairs are read for the scan, pin-check's findings are unchanged.
 */
const MODEL_ENV = /^(HF_|HUGGING_FACE_HUB_|VLLM_|TGI_|TEI_)?MODEL(_ID|_NAME|_REPO|_NAME_OR_PATH)?$/;
const REVISION_ENV = /^(HF_|VLLM_|TGI_|TEI_)?(MODEL_)?REVISION$/;
const CODE_REVISION_ENV = /CODE_REVISION$/;

/** Env pairs in a file: `- name: K` / `value: V`, `K: V`, `- K=V`, `ENV K=V`, `ENV K V`, `export K=V`. */
export function envPairs(src: string): Array<{ key: string; value: string; line: number }> {
  const out: Array<{ key: string; value: string; line: number }> = [];
  const lines = src.split(/\r?\n/);
  const q = (v: string) => unquote(v.trim());
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    if (/^\s*#/.test(l) || /#\s*nosec\b/.test(l)) continue;
    let m = /^\s*-\s+name\s*:\s*["']?([A-Z][A-Z0-9_]*)["']?\s*$/.exec(l);
    if (m) {
      const nx = /^\s*value\s*:\s*(.+?)\s*$/.exec(lines[i + 1] ?? '');
      if (nx) out.push({ key: m[1], value: q(nx[1]), line: i + 1 });
      continue;
    }
    if ((m = /^\s*(?:-\s+)?["']?([A-Z][A-Z0-9_]*)=([^\s"']+)["']?\s*$/.exec(l))) { out.push({ key: m[1], value: q(m[2]), line: i + 1 }); continue; }
    if ((m = /^\s*([A-Z][A-Z0-9_]*)\s*:\s*(\S.*?)\s*$/.exec(l))) { out.push({ key: m[1], value: q(m[2]), line: i + 1 }); continue; }
    if ((m = /^\s*(?:ENV|export)\s+(.+)$/.exec(l))) {
      const body = m[1].replace(/\s*\\\s*$/, '');
      const kv = [...body.matchAll(/([A-Z][A-Z0-9_]*)=("[^"]*"|'[^']*'|\S+)/g)];
      if (kv.length) for (const x of kv) out.push({ key: x[1], value: q(x[2]), line: i + 1 });
      else { const sp = /^([A-Z][A-Z0-9_]*)\s+(\S+)\s*$/.exec(body); if (sp) out.push({ key: sp[1], value: q(sp[2]), line: i + 1 }); }
    }
  }
  return out;
}

export function scanEnvModels(src: string, path: string, syntax: PinSyntax): PinHit[] {
  const pairs = envPairs(src);
  const rev = pairs.find((p) => REVISION_ENV.test(p.key) && !CODE_REVISION_ENV.test(p.key));
  const codeRevision = pairs.some((p) => CODE_REVISION_ENV.test(p.key));
  const trustRemoteCode = pairs.some((p) => /TRUST_REMOTE_CODE$/.test(p.key) && /^(1|true|yes)$/i.test(p.value));
  const hits: PinHit[] = [];
  for (const p of pairs) {
    if (!MODEL_ENV.test(p.key)) continue;
    const v = p.value;
    if (!v.includes('/') || /[${}]/.test(v) || looksLocal(v) || !HUB_ID.test(v) || API_PREFIXES.has(v.split('/')[0].toLowerCase())) continue;
    const revision = rev && !/[${}]/.test(rev.value) ? rev.value : undefined;
    const pinned = revision !== undefined && isPinnedRevision(revision);
    hits.push({ rule: revision ? 'pin/hf-floating-revision' : 'pin/hf-unpinned', path, line: p.line, api: `env ${p.key}`, repo: v, repoType: 'model', revision, syntax, via: 'env', trustRemoteCode, ...(pinned ? { pinned } : {}), ...(codeRevision ? { codeRevision } : {}) });
  }
  return hits;
}

// ── Notebooks ────────────────────────────────────────────────────────────────

type Cell = { cell_type?: string; source?: string | string[] };

/**
 * Code cells are read as one Python program (a notebook imports in its first
 * cell and downloads in a later one); `!cmd` lines and `%%bash` cells are read
 * as shell. Lines are reported where they sit in the .ipynb JSON, so SARIF
 * points at the file GitHub shows.
 */
export function scanNotebook(raw: string, path: string): PinHit[] {
  let nb: { cells?: Cell[] };
  try { nb = JSON.parse(raw); } catch { return []; }
  const rawStarts = lineStarts(raw);
  let cursor = 0;
  const py: string[] = [];
  const pyMap: number[] = [];
  const shell: string[] = [];
  const shellMap: number[] = [];
  for (const cell of nb.cells ?? []) {
    const parts = Array.isArray(cell.source) ? cell.source : typeof cell.source === 'string' ? cell.source.split(/(?<=\n)/) : [];
    const at: number[] = [];
    for (const part of parts) {
      const enc = JSON.stringify(part);
      const found = raw.indexOf(enc, cursor);
      if (found >= 0) { at.push(lineAt(rawStarts, found)); cursor = found + enc.length; } else at.push(at[at.length - 1] ?? lineAt(rawStarts, cursor));
    }
    if (cell.cell_type !== 'code') continue;
    const ls = parts.join('').split('\n');
    const where = (i: number) => at[i] ?? at[at.length - 1] ?? 1;
    const shellCell = /^\s*%%(bash|sh|script)\b/.test(ls[0] ?? '');
    ls.forEach((l, i) => {
      const isShell = shellCell ? i > 0 : /^\s*!/.test(l);
      shell.push(isShell ? l.replace(/^\s*!/, '') : '');
      shellMap.push(where(i));
      py.push(shellCell || /^\s*[!%]/.test(l) ? '' : l);
      pyMap.push(where(i));
    });
  }
  return [
    ...scanPython(py.join('\n'), path, (l) => pyMap[l - 1] ?? 1),
    ...scanShell(shell.join('\n'), path, (l) => shellMap[l - 1] ?? 1),
  ].sort((a, b) => a.line - b.line);
}

/** Every hit in one file; unknown kinds return nothing. */
export function scanPins(path: string, text: string): PinHit[] {
  switch (pinFileKind(path)) {
    case 'python': return scanPython(text, path);
    case 'notebook': return scanNotebook(text, path);
    case 'shell': return [...scanShell(text, path), ...scanNimModels(text, path, 'shell')].sort((a, b) => a.line - b.line);
    case 'modelfile': return scanModelfile(text, path);
    case 'yaml': {
      // A KServe `storageUri: hf://owner/model` (or any hf:// address) is a download as much as a
      // `model:` key is; without a `:revision` it loads main. The other manifest spellings stay
      // scan-only, as before.
      const own = [...scanYaml(text, path), ...scanNimModels(text, path, 'yaml')];
      const seen = new Set(own.map((h) => `${h.line}|${h.repo}`));
      const uris = scanManifestModels(text, path).filter((h) => (h.pinHint === 'kserve-uri' || h.pinHint === 'uri') && !h.pinned && !seen.has(`${h.line}|${h.repo}`));
      return [...own, ...uris].sort((a, b) => a.line - b.line);
    }
    default: return [];
  }
}

/**
 * Every Hugging Face download in one file that names a literal repo id,
 * pinned or not: the input to `neurarch scan`. A pinned hit has `pinned: true`
 * and its commit in `revision`.
 */
export function scanModelRefs(path: string, text: string): PinHit[] {
  KEEP_PINNED = true;
  try {
    const refKind = refFileKind(path);
    if (refKind === 'adapter') return scanAdapterConfig(text, path);
    if (refKind === 'json-config') return scanConfigJson(text, path);
    const kind = pinFileKind(path);
    const env = kind === 'yaml' || kind === 'shell' ? scanEnvModels(text, path, kind) : [];
    const manifest = kind === 'yaml' ? scanManifestModels(text, path) : [];
    const hits = [...scanPins(path, text).filter((h) => h.repo), ...env, ...manifest];
    // One call site can be both a download and a record (or an env pair the launch line repeats); keep the first.
    const seen = new Set<string>();
    return hits.filter((h) => { const k = `${h.line}|${h.repo}|${h.revision ?? ''}`; if (seen.has(k)) return false; seen.add(k); return true; });
  } finally { KEEP_PINNED = false; }
}

// ── Findings ─────────────────────────────────────────────────────────────────

/** How the pin is written in the file the hit came from. */
export function pinSpelling(syntax: PinSyntax, sha: string): string {
  return syntax === 'python' ? `revision="${sha}"` : syntax === 'shell' ? `--revision ${sha}` : syntax === 'json' ? `"revision": "${sha}"` : `model_revision: ${sha}`;
}

/**
 * Hits -> policy findings. `shas` maps `model:<id>` / `dataset:<id>` to the
 * current commit of `main`, when the CLI was asked to look it up; the fix then
 * names the exact sha. Without it the fix says where to read one.
 */
export function fromPinCheck(hits: PinHit[], opts: { shas?: Record<string, string>; resolvedOn?: string } = {}): Finding[] {
  return hits.map((h) => {
    const meta = PIN_RULE_META[h.rule];
    const what = !h.repo ? `${h.api} with a repo id from a variable` : h.syntax === 'python' ? `${h.api}("${h.repo}")` : h.pinHint === 'ollama' ? `${h.api} hf.co/${h.repo}` : h.pinHint === 'nim' ? `${h.api}=hf://${h.repo}` : `${h.api} ${h.repo}`;
    const noPinSyntax = h.pinHint === 'ollama' || h.pinHint === 'nim';
    const title = noPinSyntax
      ? `${what} has no revision, and ${h.pinHint === 'ollama' ? 'Ollama\'s hf.co reference' : 'NIM\'s hf:// source'} cannot take one: it loads whatever main is when it runs`
      : h.rule === 'pin/hf-floating-revision'
      ? `${what} pins "${h.revision}", a name that can move, not a commit`
      : h.rule === 'pin/hf-unpinned-dynamic'
        ? `${what} and no revision`
        : `${what} has no revision: it loads whatever main is when the job runs`;
    const key = h.repo ? `${h.repoType}:${h.repo}` : undefined;
    const sha = key ? opts.shas?.[key] : undefined;
    const base = h.repoType === 'dataset' ? 'datasets/' : '';
    const spell = (x: string) => (h.pinHint && h.repo ? manifestPinFix(h.pinHint, h.repo, x) : pinSpelling(h.syntax, x));
    const pin = sha
      ? `Pin ${spell(sha)} (the commit main pointed at${opts.resolvedOn ? ` on ${opts.resolvedOn}` : ''}).`
      : h.repo
        ? `Pin a full 40-character commit: ${spell('<sha>')}, from https://huggingface.co/${base}${h.repo}/commits/main (\`neurarch pin-check --resolve\` looks it up).`
        : `If the value is a Hub id, pass a commit with it: ${pinSpelling(h.syntax, '<sha>')}.`;
    // The preset's regex managers read the Python calls, `vllm serve` / SGLang
    // lines and YAML model keys; a CLI download line or a trtllm-serve line needs the annotation.
    const annotate = (/ download$/.test(h.api) || h.api === 'trtllm-serve') && h.repo ? ` Put \`# renovate: hf-model=${h.repo}\` on the line above so Renovate finds the pin.` : '';
    const renovate = h.repoType === 'model'
      ? ` Then extend ${RENOVATE_PRESET_URL} in renovate.json: Renovate opens a PR when a tracked model's main moves, linking what changed (${CHANGE_FEEDS_URL}).${annotate}`
      : '';
    // Ollama and NIM take no commit in the reference itself: the fix is a local copy of one revision, which Renovate cannot move.
    const fix = noPinSyntax && h.repo ? `${manifestPinFix(h.pinHint!, h.repo, sha ?? '<sha>')}.` : `${pin}${renovate}`;
    return {
      checker: 'pin' as const,
      rule: h.rule,
      severity: meta.severity,
      title,
      detail: `${meta.code}, aligned with Bandit ${meta.bandit}. ${meta.summary}`,
      fix,
      ...(h.repo ? { model: h.repo } : {}),
      path: h.path,
      line: h.line,
    };
  });
}

/**
 * A serving engine whose repository is archived, named by a file: the launch or image keeps working, but no
 * release will fix what breaks next. Read off GitHub on 2026-11-26: huggingface/text-generation-inference is
 * archived, last release v3.3.7 on 2025-12-19. Low severity: a statement about the engine's future, not a
 * defect in the change.
 */
export const ARCHIVED_ENGINES = {
  tgi: {
    label: 'Text Generation Inference (TGI)',
    pattern: /\btext-generation-launcher\b|ghcr\.io\/huggingface\/text-generation-inference|\btext-generation-inference:[\w.-]+/,
    lastRelease: 'v3.3.7 (2025-12-19)',
    url: 'https://github.com/huggingface/text-generation-inference',
  },
} as const;

export function archivedEnginesIn(text: string): Array<keyof typeof ARCHIVED_ENGINES> {
  return (Object.keys(ARCHIVED_ENGINES) as Array<keyof typeof ARCHIVED_ENGINES>).filter((k) => ARCHIVED_ENGINES[k].pattern.test(text));
}

export function archivedEngineFinding(engine: keyof typeof ARCHIVED_ENGINES): { lane: 'hygiene'; severity: 'low'; kind: string; message: string; fix: string; url: string } {
  const e = ARCHIVED_ENGINES[engine];
  return {
    lane: 'hygiene', severity: 'low', kind: 'engine-archived',
    message: `${e.label} is archived on GitHub; its last release is ${e.lastRelease}. It keeps running, but no release will fix what breaks next, and new models will not be added.`,
    fix: 'plan a move to a maintained engine (vLLM or SGLang read the same Hub models); neurarch serve-check checks the new launch before it goes live',
    url: e.url,
  };
}
