/**
 * `neurarch gate`: the checks that already exist, run as one decision.
 *
 * The site says "release gate" and the CLI had three commands a person had to
 * know to run in order and three exit codes to combine. This is the part that
 * combines them: which launches a repository contains, which verdict the three
 * results add up to, and the record of what was checked. It is pure; the
 * command (`bin/gate.mjs`) reads files and runs `scan`, `serve-check` and
 * `template-check`, and hands their results here.
 *
 * The record is the point as much as the verdict. A verdict is gone when the
 * terminal scrolls; the record says which commit of which model, which engine
 * build and which launch were checked, what each check said and what was not
 * checked, in a form another tool or a later audit can read.
 */

import { ollamaHubRef, shellCommands, pythonLaunchesIn } from './pinCheck';
import type { Standing } from './standing';

export type GateVerdict = 'admit' | 'review' | 'refuse';

export interface GateLaunch {
  /** The launch as one command line, ready for `serve-check --cmd`. */
  command: string;
  engine: 'vllm' | 'sglang';
  /** The Hub id the launch serves, when the line names one. */
  modelId?: string;
  /** The commit the launch pins with `--revision`, when it pins one: what its template is read at. */
  revision?: string;
  /** A Python launch (`LLM(...)`): its line, and the keyword arguments that are not literals in the file, so not checked. */
  line?: number;
  unresolved?: string[];
}

/**
 * vLLM's offline launches in a Python file (`LLM(...)`, `EngineArgs(...)`, `AsyncEngineArgs(...)`),
 * as the `vllm serve` line taking the same engine arguments: see `pythonLaunchesIn`.
 */
export function pythonGateLaunches(src: string): GateLaunch[] {
  return pythonLaunchesIn(src).map((l) => ({
    command: [...Object.entries(l.env).map(([k, v]) => `${k}=${v}`), ...l.words].map(quote).join(' '),
    engine: 'vllm' as const,
    modelId: l.modelId,
    ...(l.revision ? { revision: l.revision } : {}),
    line: l.line,
    ...(l.unresolved.length ? { unresolved: l.unresolved } : {}),
  }));
}

const quote = (w: string) => (/[\s"'$`\\]/.test(w) || w === '' ? `'${w.replace(/'/g, `'\\''`)}'` : w);

/**
 * Serving launches among the commands of a file: `vllm serve ...`,
 * `python -m vllm.entrypoints.openai.api_server ...`, `python -m
 * sglang.launch_server ...` and `sglang serve ...`. `commands` is what
 * `shellCommands` returns for each logical line. A manifest that hands the
 * model to a runtime as arguments has no launch line and yields nothing here.
 */
export function launchesIn(commands: string[][]): GateLaunch[] {
  const out: GateLaunch[] = [];
  const seen = new Set<string>();
  // `export VLLM_USE_V1=0` (a shell script) and `ENV VLLM_USE_V1=0` (a Dockerfile) on an earlier line: every later launch inherits it.
  const exported: Record<string, string> = {};
  for (const words of commands) {
    if ((words[0] === 'export' || words[0] === 'ENV') && words.length > 1) {
      const pairs = words.slice(1);
      if (words[0] === 'ENV' && pairs.length === 2 && !pairs[0].includes('=')) exported[pairs[0]] = pairs[1];
      else for (const w of pairs) { const m = /^([A-Za-z_][A-Za-z0-9_]*)=(.*)$/s.exec(w); if (m) exported[m[1]] = m[2]; }
      continue;
    }
    let start = -1;
    let engine: 'vllm' | 'sglang' = 'vllm';
    for (let i = 0; i < words.length - 1; i++) {
      const w = words[i];
      const nx = words[i + 1];
      if ((w === 'vllm' || w.endsWith('/vllm')) && nx === 'serve') { start = i; engine = 'vllm'; break; }
      if ((w === 'sglang' || w.endsWith('/sglang')) && nx === 'serve') { start = i; engine = 'sglang'; break; }
      if (w === '-m' && /^vllm\.entrypoints\.(openai\.)?api_server$/.test(nx)) { start = Math.max(0, i - 1); engine = 'vllm'; break; }
      if (w === '-m' && nx === 'sglang.launch_server') { start = Math.max(0, i - 1); engine = 'sglang'; break; }
    }
    if (start < 0) continue;
    const rest = words.slice(start);
    // A launch that still holds a shell variable or a template cannot be checked as written.
    if (rest.some((w) => /\$\{?[A-Za-z_]|\{\{/.test(w))) continue;
    // The assignments in front of the launch (`VLLM_USE_V1=0 vllm serve`, `env X=1 vllm serve`) go to serve-check with it: they are
    // the launch's environment, and some change what it predicts.
    const env: Record<string, string> = { ...exported };
    for (const w of words.slice(0, start)) { const m = /^([A-Za-z_][A-Za-z0-9_]*)=(.*)$/s.exec(w); if (m) env[m[1]] = m[2]; }
    const envWords = Object.entries(env).map(([k, v]) => `${k}=${v}`);
    const flag = (names: string[]) => { for (let i = 0; i < rest.length; i++) { const eq = /^(--[\w-]+)=(.*)$/.exec(rest[i]); if (eq && names.includes(eq[1])) return eq[2]; if (names.includes(rest[i])) return rest[i + 1]; } return undefined; };
    const serveAt = rest.indexOf('serve');
    const positional = serveAt >= 0 && rest[serveAt + 1] && !rest[serveAt + 1].startsWith('-') ? rest[serveAt + 1] : undefined;
    const model = positional ?? flag(['--model', '--model-path']);
    const command = [...envWords, ...rest].map(quote).join(' ');
    if (seen.has(command)) continue;
    seen.add(command);
    const revision = flag(['--revision']);
    out.push({ command, engine, ...(model && /^[\w.-]+\/[\w.-]+$/.test(model) ? { modelId: model } : {}), ...(revision && !revision.startsWith('-') ? { revision } : {}) });
  }
  return out;
}

/** Serving engines the gate recognises and does not model: no memory, fit, layout or prompt-rendering check exists for them. */
export type UnmodelledEngine = 'ollama' | 'tensorrt-llm' | 'nim' | 'tgi' | 'llama.cpp';

/** One launch of an engine the gate does not model, where a file starts it. */
export interface UnmodelledLaunch {
  engine: UnmodelledEngine;
  /** 1-based line of the launch in its file. */
  line: number;
  /** The launch as written (a command line, a Modelfile FROM, a container image), shortened. */
  command: string;
  /** The Hub id the launch serves, when the line names one. */
  modelId?: string;
}

const ENGINE_LABEL: Record<UnmodelledEngine, string> = { ollama: 'Ollama', 'tensorrt-llm': 'TensorRT-LLM', nim: 'NVIDIA NIM', tgi: 'Text Generation Inference', 'llama.cpp': 'llama.cpp' };
const HUB_REPO = /^[A-Za-z0-9][\w.-]*\/[A-Za-z0-9][\w.-]*$/;
const TRTLLM_NOT_SERVE = new Set(['disaggregated', 'disaggregated_mpi_worker', 'embeddings', 'mm_embedding_serve', 'rerank', 'mooncake_master', 'mooncake_pool_report']);

/**
 * Launches of the engines the gate does not model, in one file's text: `ollama run|pull|serve|create`
 * and a Modelfile `FROM`, `trtllm-serve`, an `nvcr.io/nim/...` image, `text-generation-launcher` or a
 * TGI image, and `llama-server`. The gate lists each under "Not checked" and counts it as unread, so a
 * repository that serves through one of them is never admitted on checks that did not run. Lines are
 * read with `\` continuations joined, `#` comments dropped, and YAML command arrays read as words.
 */
export function launchesNotModelledIn(text: string, path = ''): UnmodelledLaunch[] {
  const out: UnmodelledLaunch[] = [];
  const seen = new Set<string>();
  const add = (l: UnmodelledLaunch) => { const k = `${l.engine}|${l.command}`; if (!seen.has(k)) { seen.add(k); out.push(l); } };
  const short = (w: string[]) => { const s = w.join(' '); return s.length > 160 ? `${s.slice(0, 157)}...` : s; };
  const base = path.split('/').pop() ?? path;
  const modelfile = /^Modelfile(?:[.-][\w.-]+)?$/.test(base) || /\.modelfile$/i.test(base);
  const raw = text.split(/\r?\n/);
  const nimModel = /\bNIM_MODEL_(?:NAME|PATH)["']?\s*[=:]\s*["']?hf:\/\/([A-Za-z0-9][\w.-]*\/[A-Za-z0-9][\w.-]*)/.exec(text)?.[1]
    ?? /-\s+name\s*:\s*["']?NIM_MODEL_(?:NAME|PATH)["']?\s*\n\s*value\s*:\s*["']?hf:\/\/([A-Za-z0-9][\w.-]*\/[A-Za-z0-9][\w.-]*)/.exec(text)?.[1];
  for (let i = 0; i < raw.length; i++) {
    if (/^\s*#/.test(raw[i])) continue;
    const start = i;
    let line = raw[i].replace(/(^|\s)#.*$/, '');
    while (/\\\s*$/.test(line) && i + 1 < raw.length) { i++; line = line.replace(/\\\s*$/, ' ') + (/^\s*#/.test(raw[i]) ? '' : raw[i].replace(/(^|\s)#.*$/, '')); }
    const at = start + 1;
    if (modelfile) {
      const m = /^\s*FROM\s+(\S+)\s*$/i.exec(line);
      if (m) { const ref = ollamaHubRef(m[1]); add({ engine: 'ollama', line: at, command: line.trim(), ...(ref ? { modelId: ref.repo } : {}) }); }
      continue;
    }
    // The hf:// source belongs to the multi-LLM (1.x llm-nim) or model-free (2.x) container; a model-specific image carries its own model from NGC.
    for (const m of line.matchAll(/\bnvcr\.io\/nim\/[\w./-]+(?::[\w.-]+)?/g)) add({ engine: 'nim', line: at, command: m[0], ...(nimModel && /\/(?:llm-nim|model-free-nim)(?::|$)/.test(m[0]) ? { modelId: nimModel } : {}) });
    if (/ghcr\.io\/huggingface\/text-generation-inference/.test(line) && !/text-generation-launcher/.test(text)) add({ engine: 'tgi', line: at, command: (/ghcr\.io\/huggingface\/text-generation-inference(?::[\w.-]+)?/.exec(line) ?? [''])[0] });
    for (const words of shellCommands(line)) {
      for (let k = 0; k < words.length; k++) {
        const w = words[k];
        const is = (name: string) => w === name || w.endsWith(`/${name}`);
        if (is('ollama') && /^(run|pull|serve|create)$/.test(words[k + 1] ?? '')) {
          const ref = words[k + 2] ? ollamaHubRef(words[k + 2]) : null;
          add({ engine: 'ollama', line: at, command: short(words.slice(k)), ...(ref ? { modelId: ref.repo } : {}) });
          break;
        }
        if (is('trtllm-serve')) {
          const rest = words.slice(k + 1);
          if (rest[0] && TRTLLM_NOT_SERVE.has(rest[0])) break;
          const pos = (rest[0] === 'serve' ? rest[1] : rest[0]) ?? '';
          add({ engine: 'tensorrt-llm', line: at, command: short(words.slice(k)), ...(HUB_REPO.test(pos) ? { modelId: pos } : {}) });
          break;
        }
        if (is('text-generation-launcher')) {
          const j = words.findIndex((x) => x === '--model-id' || x.startsWith('--model-id='));
          const id = j < 0 ? '' : words[j].includes('=') ? words[j].split('=')[1] : words[j + 1] ?? '';
          add({ engine: 'tgi', line: at, command: short(words.slice(k)), ...(HUB_REPO.test(id) ? { modelId: id } : {}) });
          break;
        }
        if (is('llama-server')) {
          const j = words.findIndex((x) => x === '-hf' || x === '--hf-repo');
          const id = j < 0 ? '' : (words[j + 1] ?? '').split(':')[0];
          add({ engine: 'llama.cpp', line: at, command: short(words.slice(k)), ...(HUB_REPO.test(id) ? { modelId: id } : {}) });
          break;
        }
      }
    }
  }
  return out;
}

/**
 * The "Not checked" line for each launch the gate does not model, one per launch, worded by what is and is
 * not read for that engine. Each one is also an unread check: the caller adds one to `counts.unread` per entry.
 */
export function notModelledNotes(launches: Array<UnmodelledLaunch & { file: string }>): string[] {
  return launches.map((l) => {
    const where = `${l.file}:${l.line}`;
    const scanned = l.modelId ? ` ${l.modelId} itself was scanned (its pin, upstream changes, and, where it is pinned, the chat template at the pin against main).` : '';
    const cmd = `\`${l.command.length > 80 ? `${l.command.slice(0, 77)}...` : l.command}\``;
    switch (l.engine) {
      case 'ollama':
        return `Whether the Ollama launch ${cmd} (${where}) fits the GPU, and the prompt Ollama renders: Ollama is not modelled (it runs the GGUF through llama.cpp and renders its own Go template).${scanned}`;
      case 'tensorrt-llm':
        return `Whether ${cmd} (${where}) starts and fits: TensorRT-LLM's memory, parallel layout and prompt rendering are not modelled.${scanned}`;
      case 'nim':
        return `Whether the NIM container ${cmd} (${where}) starts and fits: NIM's engine selection and memory are not modelled.${l.modelId ? scanned : ' The model inside a model-specific NIM image comes from NGC, not the Hub, and is not read.'}`;
      case 'tgi':
        return `Whether the ${ENGINE_LABEL.tgi} launch ${cmd} (${where}) starts and fits: TGI is not modelled (its repository is archived).${scanned}`;
      case 'llama.cpp':
        return `Whether ${cmd} (${where}) starts and fits: the gate does not run llama.cpp launches yet; \`neurarch serve-check --cmd "..."\` checks one by hand.${scanned}`;
    }
  });
}

/** The card and count a SkyPilot task or a Kubernetes manifest asks for, when the file says. */
export function acceleratorsIn(text: string): { card?: string; count?: number } {
  const sky = /^\s*accelerators\s*:\s*\{?\s*["']?([A-Za-z][\w-]*)["']?\s*:\s*(\d+)/m.exec(text);
  if (sky) return { card: sky[1], count: Number(sky[2]) };
  const k8s = /nvidia\.com\/gpu["']?\s*:\s*["']?(\d+)/.exec(text);
  return k8s ? { count: Number(k8s[1]) } : {};
}

export interface GateCounts {
  /** Scan findings by severity, across every model. */
  scan: { high: number; medium: number; low: number };
  /** serve-check findings by severity, across every launch. */
  serve: { block: number; warn: number };
  /** Models whose prompt the engine renders differently from the reference. */
  promptDiffers: number;
  /**
   * Things the gate set out to check and could not read: a model the Hub did not answer for, a launch
   * serve-check could not load the config of. Counted because a gate that could not look must not say admit:
   * the first run of this command against an unreachable Hub printed ADMIT over three models it had read nothing of.
   */
  unread: number;
  /** The team's own eval commands (`--eval`) that ran and exited non-zero. Absent when none was given. */
  evalFailed?: number;
}

/** One `--eval` command as it ran: the team's own test of the model, recorded, never interpreted. */
export interface GateEval {
  /** The command as given. Kept in the local record only; the ledger line carries its sha256. */
  command: string;
  commandSha256: string;
  /** The command's exit code, or null when it did not finish (timed out, or could not start). */
  exit: number | null;
  durationMs: number;
  /** sha256 of what it printed (stdout then stderr), so two runs can be compared without storing the output. */
  outputSha256: string;
  timedOut?: boolean;
}

/**
 * One verdict from three checks.
 *   refuse: a scan finding is high, or a launch has a blocking finding, or one of the team's own eval commands failed.
 *     The first two are the cases each command already exits 1 on; an eval's non-zero exit is the team's own verdict.
 *   review: nothing blocks, and something a person should read is there: a medium scan finding, a serve-check warning, a prompt that renders differently.
 *   admit: nothing above low, and everything the gate set out to check was read.
 * Anything unread makes the verdict review at best, whatever else was found.
 * `strict` turns review into a failing exit; it does not change the verdict's name.
 */
export function gateVerdict(c: GateCounts, opts: { strict?: boolean } = {}): { verdict: GateVerdict; exit: 0 | 1; because: string[] } {
  const blocking: string[] = [];
  if (c.scan.high) blocking.push(`${c.scan.high} high scan finding${c.scan.high === 1 ? '' : 's'}`);
  if (c.serve.block) blocking.push(`${c.serve.block} launch blocker${c.serve.block === 1 ? '' : 's'}`);
  if (c.evalFailed) blocking.push(`${c.evalFailed} eval${c.evalFailed === 1 ? '' : 's'} failed`);
  if (blocking.length) return { verdict: 'refuse', exit: 1, because: blocking };
  const toRead: string[] = [];
  if (c.scan.medium) toRead.push(`${c.scan.medium} medium scan finding${c.scan.medium === 1 ? '' : 's'}`);
  if (c.serve.warn) toRead.push(`${c.serve.warn} launch warning${c.serve.warn === 1 ? '' : 's'}`);
  if (c.promptDiffers) toRead.push(`${c.promptDiffers} prompt${c.promptDiffers === 1 ? '' : 's'} rendered differently from the reference`);
  if (c.unread) toRead.push(`${c.unread} check${c.unread === 1 ? '' : 's'} could not be read`);
  if (toRead.length) return { verdict: 'review', exit: opts.strict ? 1 : 0, because: toRead };
  return { verdict: 'admit', exit: 0, because: [] };
}

export const GATE_RECORD_SCHEMA = 'https://www.neurarch.com/schema/gate-record-v1.json';

export interface GateRecord {
  $schema: string;
  tool: { name: 'neurarch'; version: string };
  at: string;
  paths: string[];
  verdict: GateVerdict;
  exit: 0 | 1;
  because: string[];
  counts: GateCounts;
  /** What the scan read: every model, the commit it is pinned to or resolves to, and its findings. */
  models: Array<{ id: string; pinned: string | null; resolvedTo: string | null; /** For a LoRA adapter: the base it is served on. */ adapterOf?: string; sites: string[]; findings: Array<{ lane: string; severity: string; kind: string; message: string; /** Set when another tool reported it: `modelaudit`. */ source?: string }> }>;
  /** Hosted API models the code names (OpenAI, Anthropic, ...), with their findings: a retired one is a call that fails. Present only when there is one. */
  hostedModels?: Array<{ id: string; sites: string[]; findings: Array<{ lane: string; severity: string; kind: string; message: string; url?: string }> }>;
  /** Each launch that was checked against a card, with the engine release its defaults came from. */
  launches: Array<{ file: string; /** The Hub id the launch serves, when the line names one. */ model?: string; command: string; engine: string; engineVersion: string | null; /** True when the file states no engine version and the newest release the tables were read from was used. */ engineVersionAssumed?: boolean; /** null when no card was given: memory and fit were not checked, everything else was. */ card: string | null; gpus: number | null; /** Engine variables in the launch's environment and what the check did with each (serveEnv.ts). */ environment?: Array<{ name: string; value: string; effect: 'modelled' | 'no-effect' | 'not-modelled' }>; findings: Array<{ severity: string; rule: string; title: string }>;
    /** The commit the launch pins with --revision, or null. With tp, pp and maxModelLen, what a benchmark of this launch is joined on. */
    revision?: string | null; tp?: number | null; pp?: number | null; maxModelLen?: number | null;
    /** True when a finding on this launch blocks: the check predicts it will not start, or not as written. */
    blocked?: boolean;
    /** What the check predicted for this launch's KV cache; null when no card was given or the engine is not sized. */
    predicted?: { kvTokens: number | null; kvBlocks: number | null; maxConcurrency: number | null } | null }>;
  /** Each model whose prompt was rendered both ways: at which revision, and the sha256 of the template that was read there. */
  prompts: Array<{ id: string; engine: string; verdict: string; at?: string; templateSha256?: string }>;
  /** The team's own eval commands, when `--eval` was given: what ran, its exit code and a digest of its output. */
  evals?: GateEval[];
  /**
   * Present when ModelAudit was asked for (`--modelaudit`): whether it ran, its version, how many files it was
   * given, and every finding it reported (the ones on a cached model also sit under that model). What it could not
   * cover is in `notChecked`.
   */
  modelaudit?: { ran: boolean; version: string | null; reason?: string; files: number; findings: Array<{ severity: string; kind: string; file: string; model?: string; message: string }> };
  /** What the gate did not check, and why. Never empty by omission: a record that lists nothing here checked everything it found. */
  notChecked: string[];
  /** The change the gate ran on: the repository, commit, ref, who triggered it and the CI run, as CI reported them or the flags gave them. */
  subject?: { repo: string | null; commit: string | null; ref: string | null; by: string | null; runUrl: string | null };
  /**
   * Present when someone let a refuse or review through anyway (`--override "<reason>"` or NEURARCH_OVERRIDE).
   * `verdict`, `exit` and `because` stay what the gate decided; the command exited 0 because of this.
   */
  override?: GateOverride;
  /**
   * Where the repository stands against the public change record: each model, whether it is pinned, and what
   * the record holds for it since the pin or over the last 30 days. Informational: it never changes the verdict
   * or the exit, and it is not carried into the ledger line. Absent with --no-summary.
   */
  standing?: Standing;
}

/** Who let a change through that the gate did not admit, why, and when. `by` is recorded as given. */
export interface GateOverride { by: string | null; reason: string; at: string }

export const GATE_OVERRIDE_REASON_MAX = 300;

/** Why an override reason cannot be used, or null when it can: required, non-empty, at most 300 characters. */
export function overrideReasonError(reason: string | undefined | null): string | null {
  const r = (reason ?? '').trim();
  if (!r) return 'an override needs a reason: --override "<why this goes live anyway>"';
  if (r.length > GATE_OVERRIDE_REASON_MAX) return `the override reason is ${r.length} characters; keep it to ${GATE_OVERRIDE_REASON_MAX}`;
  return null;
}

/**
 * Who is overriding: the CI system's account (GITHUB_ACTOR, GITLAB_USER_LOGIN), else the git author email, else
 * the operating-system user. Recorded as given; nothing here checks it, and the record says whose word it is.
 */
export function overrideBy(env: Record<string, string | undefined>, gitEmail?: string | null): string | null {
  const pick = (v: string | null | undefined) => (typeof v === 'string' && v.trim() ? v.trim() : null);
  return pick(env.GITHUB_ACTOR) ?? pick(env.GITLAB_USER_LOGIN) ?? pick(gitEmail) ?? pick(env.USER) ?? pick(env.USERNAME) ?? null;
}

/**
 * The record with an override attached, when there is something to override. An admit is returned unchanged:
 * there was nothing to let through. The verdict, exit and reasons are never touched; the override sits next to them.
 */
export function withOverride(rec: GateRecord, o: { reason: string; by: string | null; at: string }): GateRecord {
  if (rec.verdict === 'admit') return rec;
  return { ...rec, override: { by: o.by, reason: o.reason.trim(), at: o.at } };
}

/** The exit code the command returns: the gate's own, or 0 when the record carries an override. */
export function gateProcessExit(rec: GateRecord): 0 | 1 {
  return rec.override ? 0 : rec.exit;
}

export function buildGateRecord(input: Omit<GateRecord, '$schema' | 'tool' | 'verdict' | 'exit' | 'because'> & { version: string; strict?: boolean }): GateRecord {
  const { version, strict, ...rest } = input;
  const v = gateVerdict(rest.counts, { strict });
  return { $schema: GATE_RECORD_SCHEMA, tool: { name: 'neurarch', version }, ...v, ...rest };
}

// ── the ledger row ───────────────────────────────────────────────────────────

/** Which change this gate run was about. Every field is optional: a run on a laptop knows a commit and nothing else. */
export interface GateSubject { repo?: string | null; commit?: string | null; ref?: string | null; by?: string | null; runUrl?: string | null }

/**
 * The repository, commit and person a CI system says this run belongs to. GitHub Actions and GitLab CI are read;
 * anywhere else the caller fills in what it knows. `by` is the CI system's own account name for whoever triggered
 * the run, never the operating-system user: on a laptop it stays empty.
 */
export function gateSubjectFromEnv(env: Record<string, string | undefined>): GateSubject {
  if (env.GITHUB_ACTIONS === 'true' || env.GITHUB_SHA) {
    const repo = env.GITHUB_REPOSITORY ?? null;
    return {
      repo, commit: env.GITHUB_SHA ?? null, ref: env.GITHUB_HEAD_REF || env.GITHUB_REF_NAME || null, by: env.GITHUB_ACTOR ?? null,
      runUrl: repo && env.GITHUB_RUN_ID ? `${env.GITHUB_SERVER_URL ?? 'https://github.com'}/${repo}/actions/runs/${env.GITHUB_RUN_ID}` : null,
    };
  }
  if (env.GITLAB_CI === 'true') {
    return { repo: env.CI_PROJECT_PATH ?? null, commit: env.CI_COMMIT_SHA ?? null, ref: env.CI_COMMIT_REF_NAME ?? null, by: env.GITLAB_USER_LOGIN ?? null, runUrl: env.CI_JOB_URL ?? null };
  }
  return {};
}

/**
 * The subject a run records: what the flags give, else what CI reports, else (commit and ref only) what `git`
 * says about the working tree. `git` is passed in so this stays pure. Every field is present, null when unknown.
 */
export function resolveGateSubject(given: GateSubject, env: Record<string, string | undefined>, git?: { commit?: () => string | null; ref?: () => string | null }): Required<{ [K in keyof GateSubject]: string | null }> {
  const ci = gateSubjectFromEnv(env);
  const pick = (a?: string | null, b?: string | null) => (a != null && a !== '' ? a : b != null && b !== '' ? b : null);
  const commit = pick(given.commit, ci.commit) ?? git?.commit?.() ?? null;
  const ref = pick(given.ref, ci.ref) ?? (given.commit || ci.commit ? null : git?.ref?.() ?? null);
  return { repo: pick(given.repo, ci.repo), commit, ref, by: pick(given.by, ci.by), runUrl: pick(given.runUrl, ci.runUrl) };
}

/**
 * One line of the admission ledger for one gate run: the record without the finding texts and the file sites,
 * in the field names the self-hosted verifier's ledger uses (`selfhost/ledger.mjs::gateRow` re-validates exactly
 * this shape; a test feeds one through the other). The same line is appended to a local file by
 * `neurarch gate --ledger <file>` and posted by `--ledger <url>`.
 */
export function gateLedgerRow(rec: GateRecord, subject: GateSubject = {}) {
  return {
    kind: 'gate' as const,
    at: rec.at,
    ran_at: rec.at,
    tool: rec.tool,
    subject: { repo: subject.repo ?? null, commit: subject.commit ?? null, ref: subject.ref ?? null, by: subject.by ?? null, run_url: subject.runUrl ?? null },
    verdict: rec.verdict,
    exit: rec.exit,
    because: rec.because,
    counts: { scan: rec.counts.scan, serve: rec.counts.serve, prompt_differs: rec.counts.promptDiffers, unread: rec.counts.unread, ...(rec.counts.evalFailed != null ? { eval_failed: rec.counts.evalFailed } : {}) },
    models: rec.models.map((m) => ({ id: m.id, pinned: m.pinned, resolved_to: m.resolvedTo, adapter_of: m.adapterOf ?? null })),
    launches: rec.launches.map((l) => ({
      file: l.file, model: l.model ?? null, engine: l.engine, engine_version: l.engineVersion, engine_version_assumed: !!l.engineVersionAssumed,
      card: l.card, gpus: l.gpus, rules: l.findings.map((f) => f.rule),
      ...(l.tp !== undefined ? {
        revision: l.revision ?? null, tp: l.tp ?? null, pp: l.pp ?? null, max_model_len: l.maxModelLen ?? null, blocked: !!l.blocked,
        predicted: l.predicted ? { kv_tokens: l.predicted.kvTokens, kv_blocks: l.predicted.kvBlocks, max_concurrency: l.predicted.maxConcurrency } : null,
      } : {}),
    })),
    prompts: rec.prompts.map((p) => ({ id: p.id, engine: p.engine, verdict: p.verdict, at: p.at ?? null, template_sha256: p.templateSha256 ?? null })),
    ...(rec.evals ? { evals: rec.evals.map((e) => ({ command_sha256: e.commandSha256, exit: e.exit, duration_ms: e.durationMs, output_sha256: e.outputSha256, timed_out: !!e.timedOut })) } : {}),
    not_checked: rec.notChecked,
    ...(rec.override ? { override: { by: rec.override.by, reason: rec.override.reason, at: rec.override.at } } : {}),
  };
}

// ── the record as a CycloneDX BOM ────────────────────────────────────────────

/** Property names the gate adds to a BOM's metadata, one decision per BOM. Values are strings, as CycloneDX requires. */
export const GATE_BOM_PROPERTIES = {
  'neurarch:gate:verdict': 'admit, review or refuse: the release decision for the change this BOM describes.',
  'neurarch:gate:because': 'One reason the verdict is what it is (repeated).',
  'neurarch:gate:not_checked': 'One thing the gate set out to check and did not, with why (repeated).',
  'neurarch:gate:launch': 'A serving launch that was checked: file, engine and release, card and count (repeated).',
  'neurarch:gate:template_sha256': 'model@revision=sha256 of the chat template the engine will render (repeated).',
  'neurarch:gate:eval': 'A team eval that ran: exit code, sha256 of the command, sha256 of its output (repeated).',
  'neurarch:gate:override': 'Who let the change through although the verdict was not admit, when, and why. The verdict property keeps the gate\'s own verdict.',
} as const;

/**
 * Adds the gate's decision to a BOM `scanBom` built from the same models, so an AppSec or GRC tool that
 * reads CycloneDX sees not only what is in the release but whether it was admitted and on what evidence.
 * Pure: returns a new BOM.
 */
export function gateBom<B extends { metadata: { properties: Array<{ name: string; value: string }> } }>(bom: B, rec: GateRecord): B {
  const p = (name: keyof typeof GATE_BOM_PROPERTIES, value: string) => ({ name, value });
  const props = [
    p('neurarch:gate:verdict', rec.verdict),
    ...rec.because.map((b) => p('neurarch:gate:because', b)),
    ...rec.notChecked.map((n) => p('neurarch:gate:not_checked', n)),
    ...rec.launches.map((l) => p('neurarch:gate:launch', `${l.file}: ${l.engineVersion && l.engineVersion.toLowerCase().startsWith(l.engine.toLowerCase()) ? l.engineVersion : `${l.engine}${l.engineVersion ? ` ${l.engineVersion}` : ''}`} on ${l.card ? `${l.gpus ?? 1} x ${l.card}` : 'no card'}`)),
    ...rec.prompts.filter((x) => x.templateSha256).map((x) => p('neurarch:gate:template_sha256', `${x.id}@${x.at ?? 'main'}=${x.templateSha256}`)),
    ...(rec.evals ?? []).map((e) => p('neurarch:gate:eval', `exit ${e.exit ?? 'none'}${e.timedOut ? ' (timed out)' : ''}; command ${e.commandSha256}; output ${e.outputSha256}`)),
    ...(rec.override ? [p('neurarch:gate:override', `by ${rec.override.by ?? 'nobody recorded'} at ${rec.override.at}: ${rec.override.reason}`)] : []),
  ];
  return { ...bom, metadata: { ...bom.metadata, properties: [...bom.metadata.properties, ...props] } };
}
