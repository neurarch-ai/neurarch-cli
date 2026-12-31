/**
 * `neurarch scan [paths...]`: a dependency scan for the models a repository
 * pulls. Finds every Hugging Face download with a literal repo id (pinned or
 * not; the same reader as pin-check), then for each model reads the Hub API at
 * the pinned commit and at main, the recorded history at
 * neurarch.com/changes/index.json, and (pinned, moved) renders the chat
 * template at both commits. Grading is src/utils/policy/modelScan.ts.
 *
 * Network: huggingface.co and www.neurarch.com only. Nothing from the scanned
 * repository is sent anywhere; only public model ids are requested.
 */
import { readFileSync, writeFileSync, openSync, readSync, closeSync } from 'node:fs';
import { randomUUID } from 'node:crypto';
import { relative, resolve, sep, join, dirname } from 'node:path';
import { readdirSync, statSync } from 'node:fs';

const tty = process.stdout.isTTY && !process.env.NO_COLOR;
const c = (code, s) => (tty ? `\x1b[${code}m${s}\x1b[0m` : String(s));
const posix = (p) => p.split(sep).join('/');
const SKIP_DIRS = new Set(['.git', '.hg', '.svn', 'node_modules', '.venv', 'venv', 'env', '__pycache__', '.tox', '.nox', 'site-packages', '.ipynb_checkpoints']);
const FEED = process.env.NEURARCH_CHANGES_URL || 'https://www.neurarch.com/changes/index.json';
const TRACKED = process.env.NEURARCH_TRACKED_URL || 'https://www.neurarch.com/changes-feeds/advisories/index.json';
/** The engine's release notes as rows. A path instead of a URL reads a local copy (tests, a network with no way out). */
const ENGINE_RECORD = process.env.NEURARCH_ENGINE_URL || 'https://www.neurarch.com/engine-changes/vllm.json';
/** Each engine's release record. NEURARCH_ENGINE_URL keeps its old meaning (vLLM's). */
const RETIREMENTS = process.env.NEURARCH_RETIREMENTS_URL || 'https://www.neurarch.com/retirements/index.json';
const ENGINE_RECORDS = { vllm: ENGINE_RECORD, sglang: process.env.NEURARCH_SGLANG_ENGINE_URL || 'https://www.neurarch.com/engine-changes/sglang.json' };
const ENGINE_LABEL = { vllm: 'vLLM', sglang: 'SGLang' };

const HELP = `neurarch scan: a dependency scan for the models your code pulls

  npx neurarch scan [paths...] [--json] [--no-template] [--no-adapter] [--no-engine] [--fix] [--cyclonedx out.cdx.json]
      [--vllm-version V] [--sglang-version V] [--modelaudit [--modelaudit-timeout SECONDS]]

Finds every Hugging Face model your .py, .ipynb, YAML, shell scripts,
Dockerfiles and Ollama Modelfiles download (from_pretrained, vllm serve,
trtllm-serve, ollama run|pull hf.co/..., NIM_MODEL_PATH=hf://..., hf
download, base_model:, ...), pinned or not. For each one it reports, in three lanes:

  security   Python the loader runs from the repo (auto_map) that is unpinned,
             changed since your pin, or lives in another repository that
             revision= does not pin; weights only in pickle formats.
  behavior   what differs between your pin and main, by file hash: weights,
             tokenizer, config (or that only the README moved, so the pin is
             safe to move); recorded upstream changes since your pin from
             neurarch.com/changes; and whether the chat template now renders a
             different prompt.
  hygiene    downloads not pinned to a commit.

LoRA adapters are read where they are named: PeftModel.from_pretrained, vLLM
--lora-modules, SGLang --lora-paths, and an exported adapter_config.json. For
each one the scan reads the tensor names in the adapter's and the base's
safetensors headers (no weights are downloaded) and reports an adapter whose
modules do not exist in the base, or that sits a level off (the layout vLLM
0.32.0 and earlier loaded without an error and never applied), and reads
use_rslora and use_dora from adapter_config.json: vLLM applies rsLoRA's scaling
from 0.7.0 and ignores it before, SGLang does not apply it, and neither engine
loads a DoRA adapter. The engine version is read from the same file when it is
there (an image tag, a pip pin); --vllm-version / --sglang-version give it for
files that launch the engine and state none (neurarch gate passes its own).

The engine is a dependency too. When a file states its vLLM version, the scan
lists what later vLLM release notes record for the model family that file
serves (adapter loading, tool calling, prompt rendering, quantization) and the
breaking changes and removals since, each with its pull request. It says what
the notes say changed, never whether your outputs change. --no-engine skips it.

Host retirement dates come last, at low severity: when Together AI or Tinker
removes a model the scan found from serverless inference, fine-tuning or
training, with the date and the host's suggested replacement, read daily from
each host's deprecations page (neurarch.com/retirements/index.json). Your own
copy of the model is unaffected; it matters if you fine-tune or serve it there.

Hosted API models count too. A model id the code names as a string (an OpenAI
or Anthropic model, or a LiteLLM entry like openai/<id>) that its host has
dated for retirement is listed with the date and the replacement: low while it
still answers, medium once the date has passed, because calls to it fail. Only
ids on the host's own deprecations page are matched, so no other string is
read as a model.

Deployment manifests are read in the spellings their tools use: an
hf://owner/model[:revision] address (KServe storageUri, KServe
LLMInferenceService, llm-d modelArtifacts), a flag inside a YAML list or a
split entrypoint and command (--model_id for the KServe Hugging Face runtime,
--model-path for SGLang), model_source (Ray Serve) and modelURL (the vLLM
production stack). The fix is written the way that format takes a commit.

It also reads repo ids and commits held in module constants (MODEL_ID = ...),
pin tables (a dict of repo id to commit, the way hand-pinned repos keep them),
metadata records (MTEB's ModelMeta(name=..., revision=...)) and serving env
vars in manifests, compose files and Dockerfiles (MODEL_ID, REVISION); ids
that reach a load as a default value (a parameter default, an argparse
default, an instance attribute, an os.getenv fallback), marked as such; and
LangChain / LlamaIndex HuggingFaceEmbedding(s). An id that travels through a
registry dict or another file before it is loaded is not followed yet.

  --fix    hold the code you run today: add code_revision= (pinned to the
           code repository's current commit) where a model imports code from
           another repository, and revision= where a remote-code load is not
           pinned. Edits .py files and shell launch lines in place; review with
           git diff. Calls it cannot edit safely are listed, not guessed.
  --cyclonedx F  (alias --bom) write a CycloneDX 1.6 BOM: one component per model (purl at the
           commit), cross-repository code as a dependency, each finding as a
           vulnerability entry mapped to NIST SP 800-218A / AI 600-1.

  --modelaudit  also run ModelAudit (pip install modelaudit; github.com/promptfoo/modelaudit),
           when it is on PATH, over the model files on this machine: weights,
           archives and chat templates under the scanned paths, and each
           pinned model's snapshot at that commit in the local Hugging Face
           cache (nothing is downloaded). Its critical and warning issues join
           the security lane as high and medium, marked "modelaudit"; ours
           stay. Its coverage limits, a pinned model not in the cache and a
           model with no pin are listed as not checked. Not installed is "not
           run", never a pass. The child never sees OPENAI_* (its AI triage
           is off: --no-triage) and its telemetry is off. defaults: {
           modelaudit: true } in .neurarch.yml turns it on; --no-modelaudit
           off. --modelaudit-timeout (default 600 s) bounds the run.

Exit 1 when any finding is high. Reads huggingface.co and www.neurarch.com;
set HF_TOKEN for gated repos. Only public model ids leave your machine.
`;

export function* walk(abs, kindOf) {
  let st;
  try { st = statSync(abs); } catch { return; }
  if (st.isFile()) { if (kindOf(abs) && st.size <= 5 * 1024 * 1024) yield abs; return; }
  if (!st.isDirectory()) return;
  let entries;
  try { entries = readdirSync(abs, { withFileTypes: true }); } catch { return; }
  for (const e of entries.sort((a, b) => a.name.localeCompare(b.name))) {
    if (e.isDirectory() && SKIP_DIRS.has(e.name)) continue;
    if (e.isSymbolicLink()) continue;
    yield* walk(join(abs, e.name), kindOf);
  }
}

const headers = () => (process.env.HF_TOKEN ? { Authorization: `Bearer ${process.env.HF_TOKEN}` } : {});
async function getJson(url, h = {}) {
  try {
    const r = await fetch(url, { headers: h, signal: AbortSignal.timeout(20_000) });
    return r.ok ? await r.json() : null;
  } catch { return null; }
}
const hubInfo = (id, rev) => getJson(`https://huggingface.co/api/models/${id}/revision/${encodeURIComponent(rev)}?blobs=true`, headers());
/** The read at a pin, with how it went: a 404 is the Hub saying the revision does not exist, anything else is no answer. */
async function hubInfoAt(id, rev) {
  try {
    const r = await fetch(`https://huggingface.co/api/models/${id}/revision/${encodeURIComponent(rev)}?blobs=true`, { headers: headers(), signal: AbortSignal.timeout(20_000) });
    if (r.ok) return { info: await r.json(), status: r.status };
    try { await r.body?.cancel(); } catch { /* nothing to cancel */ }
    return { info: null, status: r.status };
  } catch { return { info: null, status: 0 }; }
}

async function rawConfig(id, rev) {
  try {
    const r = await fetch(`https://huggingface.co/${id}/resolve/${encodeURIComponent(rev)}/config.json`, { headers: headers(), signal: AbortSignal.timeout(20_000) });
    return r.ok ? await r.json() : null;
  } catch { return null; }
}

async function templateAt(id, rev) {
  const get = async (f) => {
    try {
      const r = await fetch(`https://huggingface.co/${id}/resolve/${encodeURIComponent(rev)}/${f}`, { headers: headers(), signal: AbortSignal.timeout(20_000) });
      return r.ok ? r.text() : null;
    } catch { return null; }
  };
  const [jinja, tokRaw] = await Promise.all([get('chat_template.jinja'), get('tokenizer_config.json')]);
  let tok = null;
  try { tok = tokRaw ? JSON.parse(tokRaw) : null; } catch { tok = null; }
  const t = tok?.chat_template;
  const text = jinja ?? (typeof t === 'string' ? t : Array.isArray(t) ? (t.find((x) => x?.name === 'default') ?? t[0])?.template : null);
  const tx = (v) => (v && typeof v === 'object' ? v.content : typeof v === 'string' ? v : null);
  return text ? { text, specials: { bos_token: tx(tok?.bos_token), eos_token: tx(tok?.eos_token) } } : null;
}

/** Tensor names from a safetensors header: 8 bytes of length, then JSON. Range requests only; a server that ignores Range is not read. */
async function remoteTensorNames(id, rev, file) {
  const url = `https://huggingface.co/${id}/resolve/${encodeURIComponent(rev)}/${file.split('/').map(encodeURIComponent).join('/')}`;
  try {
    const r1 = await fetch(url, { headers: { ...headers(), Range: 'bytes=0-7' }, signal: AbortSignal.timeout(20_000) });
    if (r1.status !== 206) { try { await r1.body?.cancel(); } catch { /* nothing to cancel */ } return null; }
    const n = Number(new DataView(await r1.arrayBuffer()).getBigUint64(0, true));
    if (!(n > 1 && n < 100 * 1024 * 1024)) return null;
    const r2 = await fetch(url, { headers: { ...headers(), Range: `bytes=8-${7 + n}` }, signal: AbortSignal.timeout(30_000) });
    if (r2.status !== 206) { try { await r2.body?.cancel(); } catch { /* nothing to cancel */ } return null; }
    return Object.keys(JSON.parse(await r2.text())).filter((k) => k !== '__metadata__');
  } catch { return null; }
}
function localTensorNames(abs) {
  let fd;
  try {
    fd = openSync(abs, 'r');
    const head = Buffer.alloc(8);
    if (readSync(fd, head, 0, 8, 0) !== 8) return null;
    const n = Number(head.readBigUInt64LE(0));
    if (!(n > 1 && n < 100 * 1024 * 1024)) return null;
    const body = Buffer.alloc(n);
    if (readSync(fd, body, 0, n, 8) !== n) return null;
    return Object.keys(JSON.parse(body.toString('utf8'))).filter((k) => k !== '__metadata__');
  } catch { return null; } finally { if (fd !== undefined) try { closeSync(fd); } catch { /* already closed */ } }
}
const baseNamesCache = new Map();
/** Every tensor name in a base checkpoint's root safetensors files, from their headers. */
function baseTensorNames(id, rev) {
  const k = `${id}@${rev}`;
  if (!baseNamesCache.has(k)) baseNamesCache.set(k, (async () => {
    const info = await hubInfo(id, rev);
    const files = (info?.siblings ?? []).map((x) => x.rfilename).filter((f) => f.endsWith('.safetensors') && !f.includes('/') && !/adapter_model|optimizer|training_args/.test(f)).slice(0, 96);
    if (!files.length) return null;
    const out = [];
    for (let i = 0; i < files.length; i += 6) {
      const part = await Promise.all(files.slice(i, i + 6).map((f) => remoteTensorNames(id, info.sha ?? rev, f)));
      if (part.some((x) => x === null)) return null;
      for (const names of part) out.push(...names);
    }
    return out;
  })());
  return baseNamesCache.get(k);
}
async function remoteJson(id, rev, file) {
  try {
    const r = await fetch(`https://huggingface.co/${id}/resolve/${encodeURIComponent(rev)}/${file}`, { headers: headers(), signal: AbortSignal.timeout(20_000) });
    return r.ok ? await r.json() : null;
  } catch { return null; }
}
const LANE_RANK = { security: 0, behavior: 1, hygiene: 2 };
const SEV_RANK = { high: 0, medium: 1, low: 2 };

/**
 * For every adapter the scan found, compare its tensor names with its base's.
 * An adapter named by Hub id (PeftModel.from_pretrained, a launch flag) is read
 * from the Hub; an exported adapter directory in the scanned tree is read from
 * disk. Findings land on the adapter's own entry, or on the base's for a local
 * adapter directory.
 */
async function adapterPass(results, root, L) {
  const hubId = (s) => typeof s === 'string' && /^[A-Za-z0-9][\w.-]*\/[\w.-]+$/.test(s);
  for (const r of results) {
    const seen = new Set();
    for (const h of r.hits) {
      let adapterNames = null;
      let base;
      let recordedBase;
      let baseCommitRecorded;
      let cfg = null;
      if (h.adapter && r.mainSha) {
        cfg = await remoteJson(r.id, r.pinned ?? r.mainSha, 'adapter_config.json');
        if (!cfg) continue; // not an adapter repo after all, or unreadable
        recordedBase = hubId(cfg.base_model_name_or_path) ? cfg.base_model_name_or_path : undefined;
        baseCommitRecorded = typeof cfg.revision === 'string' && /^[0-9a-f]{40}$/.test(cfg.revision);
        base = h.servedBase ?? recordedBase;
        adapterNames = await remoteTensorNames(r.id, r.pinned ?? r.mainSha, 'adapter_model.safetensors');
      } else if (h.edge === 'adapter-base') {
        base = r.id;
        try { cfg = JSON.parse(readFileSync(resolve(root, h.path), 'utf8')); } catch { cfg = null; }
        adapterNames = localTensorNames(resolve(root, dirname(h.path), 'adapter_model.safetensors'));
      } else continue;
      if (!base) continue;
      const key = `${base}|${h.engine?.name ?? ''}|${h.engine?.version ?? ''}`;
      if (seen.has(key)) continue;
      seen.add(key);
      const baseRev = h.edge === 'adapter-base' ? (r.pinned ?? 'main') : 'main';
      const baseNames = adapterNames ? await baseTensorNames(base, baseRev) : null;
      const layout = adapterNames && baseNames ? L.adapterLayout(adapterNames, baseNames) : null;
      const found = L.assessAdapter({ adapter: h.adapter ? r.id : dirname(h.path), base, layout, engine: h.engine, recordedBase: h.servedBase ? recordedBase : undefined, baseCommitRecorded: h.adapter ? baseCommitRecorded : undefined, ...(cfg ? { rslora: cfg.use_rslora === true, dora: cfg.use_dora === true } : {}) });
      for (const f of found) if (!r.findings.some((x) => x.kind === f.kind && x.message === f.message)) r.findings.push(f);
      (r.adapterChecks ??= []).push({ base, engine: h.engine ?? null, layout: layout ? { modules: layout.modules, verdict: layout.verdict, wrapper: layout.wrapper ?? null } : null });
    }
    r.findings.sort((a, b) => LANE_RANK[a.lane] - LANE_RANK[b.lane] || SEV_RANK[a.severity] - SEV_RANK[b.severity]);
  }
}

const SEV = { high: '31', medium: '33', low: '2' };

/**
 * The engine as a dependency: for every model served from a file that states its
 * vLLM version, what later release notes record. The record is fetched once, and
 * only when some file states a version. The breaking changes of a version are
 * told once, under the first model served on it, not under every model.
 */
async function enginePass(results, L) {
  // Every (engine, version) a file states, for the engines that have a record.
  const stated = (r) => {
    const out = new Map();
    for (const h of r.hits) if (h.engine?.version && ENGINE_RECORDS[h.engine.name]) out.set(`${h.engine.name}@${h.engine.version}`, h.engine);
    return [...out.values()];
  };
  const wanted = [...new Set(results.flatMap((r) => stated(r).map((e) => e.name)))];
  if (!wanted.length) return null;
  const records = {};
  const unavailable = [];
  for (const name of wanted) {
    const src = ENGINE_RECORDS[name];
    let record = null;
    try { record = /^https?:/.test(src) ? await getJson(src) : JSON.parse(readFileSync(src, 'utf8')); } catch { record = null; }
    if (record?.releases?.length) records[name] = { engine: name, ...record }; else unavailable.push(name);
  }
  // One note per engine version, model family and adapter use: a file that serves twenty Qwen
  // models on one image gets it once, under the first, with the count of the others.
  const notes = new Map();
  const toldBreaking = new Set();
  for (const r of results) {
    for (const eng of stated(r)) {
      const record = records[eng.name];
      if (!record) continue;
      const hit = r.hits.find((h) => h.engine?.name === eng.name && h.engine?.version === eng.version);
      // An adapter is judged by the family of the base it is served on.
      const adapter = r.hits.some((h) => h.adapter);
      const since = L.engineChangesSince(record, eng.version, hit?.servedBase ?? r.id, { adapter });
      if (!since) continue;
      const key = `${eng.name}|${since.version}|${since.family ?? ''}|${adapter ? 'a' : ''}`;
      const seen = notes.get(key);
      if (seen) { seen.others++; continue; }
      const first = !toldBreaking.has(`${eng.name}@${since.version}`);
      toldBreaking.add(`${eng.name}@${since.version}`);
      const found = L.assessEngine(first ? since : { ...since, breaking: [] });
      if (!found.length) continue;
      r.findings.push(...found);
      notes.set(key, { finding: found[0], others: 0 });
      (r.engineChanges ??= []).push({ engine: eng.name, version: since.version, latest: since.latest, behind: since.behind, family: since.family ?? null, rows: since.rows.slice(0, 8), breaking: first ? since.breaking.slice(0, 8) : [] });
    }
  }
  for (const n of notes.values()) if (n.others) n.finding.message += ` The same holds for ${n.others} other model${n.others === 1 ? '' : 's'} in this scan served the same way.`;
  const read = Object.values(records);
  return {
    records: read.map((rec) => ({ engine: rec.engine, url: ENGINE_RECORDS[rec.engine], asOf: rec.asOf, releases: rec.releases.length })),
    ...(unavailable.length ? { unavailable: true, unavailableEngines: unavailable } : {}),
    // kept for readers of the 0.5.0 shape
    ...(read[0] ? { url: ENGINE_RECORDS[read[0].engine], asOf: read[0].asOf, releases: read[0].releases.length } : {}),
  };
}

/** How a call site takes a pin: a manifest's own form, a launch flag, or the Python keyword. */
const spellingOf = (h) => (h.pinHint ? `manifest:${h.pinHint}` : h.adapter || h.edge === 'adapter-base' || h.via === 'env' || h.via === 'record' || h.via === 'config' || h.via === 'default' || h.syntax === 'json' ? `other:${h.path}` : h.syntax);
function fixPerForm(r, L) {
  const seen = new Map();
  for (const h of r.hits) {
    const k = spellingOf(h);
    if (seen.has(k)) continue;
    seen.set(k, `${h.path}:${h.line}: ${h.pinHint ? L.manifestPinFix(h.pinHint, r.id, r.mainSha) : L.pinSpelling(h.syntax, r.mainSha)}`);
  }
  return [...seen.values()].join('; ') || `revision="${r.mainSha}"`;
}

export async function scanCommand(args, engine) {
  const L = await import('../policy.bundle.mjs');
  const o = { paths: [], template: true, adapter: true, engine: true };
  const skip = new Set();
  for (const [i, a] of args.entries()) {
    if (skip.has(i)) continue;
    if (a === '-h' || a === '--help') { process.stdout.write(HELP); return 0; }
    if (a === '--json') o.json = true;
    else if (a === '--no-template') o.template = false;
    else if (a === '--no-adapter') o.adapter = false;
    else if (a === '--no-engine') o.engine = false;
    else if (a === '--fix') o.fix = true;
    else if (a === '--modelaudit') o.modelaudit = true;
    else if (a === '--no-modelaudit') o.modelaudit = false;
    else if (a === '--modelaudit-timeout' || a.startsWith('--modelaudit-timeout=')) { const v = a.includes('=') ? a.slice(a.indexOf('=') + 1) : args[i + 1]; if (!a.includes('=')) skip.add(i + 1); o.modelauditTimeout = Number(v); if (!(o.modelauditTimeout > 0)) { process.stderr.write('neurarch scan: --modelaudit-timeout must be a positive number of seconds\n'); return 2; } }
    else if (a === '--vllm-version' || a === '--sglang-version') { const v = args[i + 1]; if (!v || v.startsWith('-')) { process.stderr.write(`neurarch scan: ${a} needs a version\n`); return 2; } o[a === '--vllm-version' ? 'vllmVersion' : 'sglangVersion'] = v; skip.add(i + 1); }
    else if (a === '--cyclonedx' || a === '--bom') { o.bom = args[args.indexOf(a) + 1]; if (!o.bom || o.bom.startsWith('-')) { process.stderr.write(`neurarch scan: ${a} needs a file path\n`); return 2; } skip.add(args.indexOf(a) + 1); }
    else if (a.startsWith('-')) { process.stderr.write(`neurarch scan: unknown flag ${a} (--help)\n`); return 2; }
    else o.paths.push(a);
  }
  if (!o.paths.length) o.paths.push('.');
  if (o.modelaudit === undefined) o.modelaudit = (await (await import('./policy.mjs')).policyDefaults()).modelaudit === true;
  const root = process.cwd();
  const refs = [];
  let files = 0;
  // Read first: the hosted API ids (OpenAI, Anthropic) the record has a date for are what the file loop looks for.
  const retirements = await getJson(RETIREMENTS);
  const apiKnown = new Set((retirements?.rows ?? []).filter((r) => L.API_HOSTS.includes(r.host)).map((r) => r.model));
  const apiSites = new Map();
  const archivedSites = new Map();
  const notModelled = [];
  const ociRefs = [];
  for (const p of o.paths) {
    const abs = resolve(p);
    try { statSync(abs); } catch { process.stderr.write(`neurarch scan: ${p}: no such file or directory\n`); return 2; }
    for (const f of walk(abs, (x) => L.refFileKind(posix(x)))) {
      let text;
      try { text = readFileSync(f, 'utf8'); } catch { continue; }
      files++;
      const rel = posix(relative(root, f)) || posix(f);
      // A file that launches an engine and states no release takes the one given on the command line (the gate passes its own).
      const stated = L.engineIn(text);
      const given = stated?.name === 'vllm' ? o.vllmVersion : stated?.name === 'sglang' ? o.sglangVersion : undefined;
      const engine = stated && !stated.version && given ? { ...stated, version: given } : stated;
      for (const h of L.scanModelRefs(rel, text)) if (h.repoType === 'model') refs.push(engine ? { ...h, engine } : h);
      for (const u of L.launchesNotModelledIn(text, rel)) notModelled.push({ file: rel, ...u });
      if (/\.ya?ml$/i.test(rel)) for (const o of L.scanOciModelRefs(text)) ociRefs.push({ file: rel, ...o });
      for (const e of L.archivedEnginesIn(text)) { if (!archivedSites.has(e)) archivedSites.set(e, []); archivedSites.get(e).push(rel); }
      if (apiKnown.size) for (const a of L.apiModelRefs(text, apiKnown)) { if (!apiSites.has(a.id)) apiSites.set(a.id, []); apiSites.get(a.id).push(`${rel}:${a.line}`); }
    }
  }

  // One assessment per (model, pin); call sites listed under it.
  const groups = new Map();
  const codeHeads = new Map();
  for (const h of refs) {
    const pin = h.pinned ? h.revision : undefined;
    const k = `${h.repo}@${pin ?? ''}`;
    if (!groups.has(k)) groups.set(k, { id: h.repo, pinned: pin, sites: [], hits: [], codeRevision: true });
    const g = groups.get(k);
    g.sites.push(`${h.path}:${h.line}`);
    // The id reaches this call only when nothing overrides it (a parameter, argparse or env default).
    if (h.via === 'default') (g.defaultSites ??= []).push(`${h.path}:${h.line}`);
    g.hits.push(h);
    if (!h.codeRevision) g.codeRevision = false;
  }
  // Repository Python runs only with trust_remote_code. When every reference to a model says it is off
  // (a serving image without TRUST_REMOTE_CODE, a from_pretrained call that does not pass it), there is
  // no remote-code finding to make; one reference that passes it, or that cannot say, keeps them.
  for (const g of groups.values()) g.remoteCodeRuns = g.hits.every((h) => h.trustRemoteCode === false) ? false : undefined;

  const [feed, advisories] = await Promise.all([getJson(FEED), getJson(TRACKED)]);
  const recorded = feed?.changes ?? null;
  const securityRecorded = (feed?.lanes ?? []).filter((l) => l.lane === 'security');
  const tracked = new Set((advisories?.advisories ?? []).map((a) => a.model));
  for (const ch of recorded ?? []) tracked.add(ch.id);

  // The Hub's summary drops the auto_map of tokenizer_config.json and the processor configs: read the files
  // themselves when the repository holds Python and the summary names none (see codeMapFilesToRead).
  const withCode = async (id, info) => {
    const files = L.codeMapFilesToRead(info);
    if (!files.length) return info;
    const read = await Promise.all(files.map((f) => getJson(`https://huggingface.co/${id}/resolve/${encodeURIComponent(info.sha ?? 'main')}/${f}`, headers())));
    return L.withCodeMaps(info, read);
  };
  const results = [];
  for (const g of groups.values()) {
    const [mainRead, pinRead] = await Promise.all([hubInfo(g.id, 'main'), g.pinned ? hubInfoAt(g.id, g.pinned) : null]);
    const atMain = await withCode(g.id, mainRead);
    const atPin = await withCode(g.id, pinRead?.info ?? null);
    // The Hub answered for the repository and said 404 for the revision: that commit does not exist, and a
    // load pinned to it fails. Without an answer for main the 404 could be the repository itself, so it stays unread.
    const pinState = g.pinned && !atPin && atMain ? (pinRead?.status === 404 ? 'missing' : 'unread') : undefined;
    // A default like name="base" that the Hub does not know is a word, not a model.
    if (!atMain && !atPin && !g.id.includes('/') && g.hits.every((h) => h.via === 'default')) continue;
    // A JSON config key like model_id also holds API model names (openai/gpt-4o): a value the Hub does not know is not a model reference.
    if (!atMain && !atPin && g.hits.every((h) => h.via === 'config')) continue;
    let templateVerdict = null;
    const moved = g.pinned && atMain?.sha && !atMain.sha.startsWith(g.pinned);
    if (o.template && moved && engine?.checkRevision) {
      const [a, b] = await Promise.all([templateAt(g.id, g.pinned), templateAt(g.id, atMain.sha)]);
      if (a && b) {
        try { templateVerdict = engine.checkRevision(a.text, b.text, 'vllm', a.specials, b.specials).verdict; } catch { templateVerdict = null; }
      }
    }
    const [rawConfigMain, rawConfigPin] = await Promise.all([atMain?.sha ? rawConfig(g.id, atMain.sha) : null, g.pinned ? rawConfig(g.id, g.pinned) : null]);
    const code = g.remoteCodeRuns === false ? { declared: false, crossRepo: [] } : L.remoteCodeOf(atMain ?? atPin, g.id);
    const codeRepos = [];
    for (const repo of code.crossRepo) {
      if (!codeHeads.has(repo)) codeHeads.set(repo, hubInfo(repo, 'main').then((x) => x?.sha ?? null));
      codeRepos.push({ id: repo, sha: await codeHeads.get(repo), held: g.codeRevision });
    }
    const findings = atMain || atPin
      ? L.assessRef({ id: g.id, pinned: g.pinned, codeRevision: g.codeRevision, atMain, atPin, ...(pinState ? { pinRead: pinState } : {}), recorded, tracked: tracked.has(g.id), templateVerdict, rawConfigMain, rawConfigPin, remoteCodeRuns: g.remoteCodeRuns, securityRecorded: g.remoteCodeRuns === false ? [] : securityRecorded })
      : [{ lane: 'hygiene', severity: 'low', kind: 'unreadable', message: 'The Hub did not answer for this id (private, gated without HF_TOKEN, renamed or deleted). A deleted author name can be re-registered by someone else; check who owns it now.' }];
    results.push({ ...g, mainSha: atMain?.sha ?? null, pinnedDate: atPin?.lastModified ?? null, ...(atMain?.id && atMain.id !== g.id ? { hubId: atMain.id } : {}), tracked: tracked.has(g.id), remoteCode: code.declared, codeRepos, findings });
  }
  // Host retirement dates (Together, Tinker), low severity: a dated fact for teams that fine-tune or serve there.
  const today = new Date().toISOString().slice(0, 10);
  if (retirements?.rows) for (const r of results) r.findings.push(...L.retirementFindings(r.id, retirements.rows, today));
  // Hosted API models the code names, with the date their host retires them (OpenAI, Anthropic).
  const archivedEngines = [...archivedSites].map(([engine, sites]) => ({ engine, sites, findings: [L.archivedEngineFinding(engine)] }));
  const hostedModels = [...apiSites].map(([id, sites]) => ({ id, sites, findings: L.apiRetirementFindings(id, retirements?.rows ?? [], today) })).filter((h) => h.findings.length);
  if (o.adapter) await adapterPass(results, root, L);
  const engineNote = o.engine ? await enginePass(results, L) : null;
  for (const r of results) {
    // An exported adapter that names its base without a commit: say that, in the file's own terms.
    if (r.hits.every((h) => h.edge === 'adapter-base')) for (const f of r.findings) if (f.kind === 'unpinned') { f.message = `The adapter config at ${r.hits[0].path} names ${r.id} as its base without a commit, so nothing records which revision the adapter was trained against; PEFT attaches it to whatever main has that day.`; f.fix = r.mainSha ? `"revision": "${r.mainSha}" in adapter_config.json, if that is the commit you trained on` : f.fix; }
    // A deployment manifest: say the pin the way that format takes it (an hf:// address, a runtime flag, a chart value).
    if (r.mainSha && r.hits.every((h) => h.pinHint)) for (const f of r.findings) if (f.kind === 'unpinned') f.fix = L.manifestPinFix(r.hits[0].pinHint, r.id, r.mainSha);
    // Ollama's hf.co reference and NIM's hf:// source take no commit at all: say so, and give the way to hold one revision.
    const noPin = r.hits.length && r.hits.every((h) => h.pinHint === 'ollama') ? 'ollama' : r.hits.length && r.hits.every((h) => h.pinHint === 'nim') ? 'nim' : r.hits.length && r.hits.every((h) => h.pinHint === 'aibrix') ? 'aibrix' : null;
    const noPinSource = { ollama: "Ollama's hf.co reference", nim: "NIM's hf:// source", aibrix: "AIBrix's artifactURL" };
    if (noPin) for (const f of r.findings) if (f.kind === 'unpinned') {
      f.message = `Not pinned to a commit, and ${noPinSource[noPin]} has no way to take one: every ${noPin === 'ollama' ? 'pull' : noPin === 'aibrix' ? 'load' : 'container start'} loads whatever ${r.id} has on main that day.`;
      f.fix = L.manifestPinFix(noPin, r.id, r.mainSha ?? '<sha>');
    }
    // A launch line (`vllm serve`, `sglang`, `hf download`) in a shell script or a YAML run block takes the pin
    // as a flag, a YAML model key as a sibling key; only a Python call takes revision="...". When the call sites
    // use different forms (a manifest and a launch line), the fix names each one.
    const forms = new Set(r.hits.map(spellingOf));
    if (r.mainSha && ![...forms].some((k) => k.startsWith('other:'))) {
      const only = forms.size === 1 ? [...forms][0] : null;
      const fix = only === 'shell' || only === 'yaml' ? L.pinSpelling(only, r.mainSha) : forms.size > 1 ? fixPerForm(r, L) : null;
      if (fix) for (const f of r.findings) if (f.kind === 'unpinned') f.fix = fix;
    }
    // An adapter handed to the server by id: the launch flag takes no revision.
    if (r.hits.every((h) => h.adapter && h.syntax === 'shell')) for (const f of r.findings) if (f.kind === 'unpinned') f.fix = r.mainSha ? `hf download ${r.id} --revision ${r.mainSha} --local-dir <dir>, then pass the directory to the launch flag (it takes no revision)` : f.fix;
  }
  // Models held as OCI artifacts (a KitOps ModelKit, a ModelPack artifact, a KServe modelcar, a NIM image): pinned only by
  // a digest. The Hub is not read for them, so the only finding is the pin, and the contents are said to be unread.
  const ociGroups = new Map();
  for (const x of ociRefs) {
    const key = `${x.ref}|${x.pinnable}`;
    if (!ociGroups.has(key)) ociGroups.set(key, { ...x, sites: [] });
    ociGroups.get(key).sites.push(`${x.file}:${x.line}`);
  }
  for (const x of ociGroups.values()) {
    const findings = x.digest
      ? [{ lane: 'hygiene', severity: 'low', kind: 'oci-contents-unread', message: `Pinned by digest (${x.digest.slice(0, 19)}...). The artifact's contents (config, tokenizer, template) are not read by the scan, which reads the Hugging Face Hub.` }]
      : [{ lane: 'hygiene', severity: 'medium', kind: 'unpinned', message: x.pinnable
          ? `Not pinned to a digest: ${x.ref} names a tag, which can be pushed again, so every pull loads whatever the tag points at that day.`
          : `Not pinned to a digest, and this field cannot take one: the NIM operator builds the image as repository:tag, so ${x.ref} loads whatever the tag points at that day.`,
          fix: x.pinnable ? `Write it as ${x.ref.replace(/[:@][^/]*$/, '')}@sha256:<digest> (crane digest ${x.ref.replace(/^(kit|oci):\/\//, '')}).` : 'Mirror the digest you tested under a tag nobody re-pushes, and serve that tag.' }];
    results.push({ id: x.ref, oci: true, pinned: x.digest, mainSha: null, sites: x.sites, hits: [], tracked: false, remoteCode: false, codeRepos: [], findings });
  }
  // ModelAudit, when asked for: its findings on a cached model join that model's; on a file in the repository they stand alone.
  const ma = o.modelaudit ? await (await import('./modelaudit.mjs')).modelAuditPass(results, o.paths.map((p) => resolve(p)), root, L, { timeoutSeconds: o.modelauditTimeout ?? 600 }) : null;
  if (ma) for (const f of ma.findings) if (f.model) results.find((r) => r.id === f.model && !r.oci && r.pinned)?.findings.push({ lane: f.lane, severity: f.severity, kind: f.kind, message: f.message, source: f.source });
  const maLocal = ma ? ma.findings.filter((f) => !f.model) : [];
  const fixes = o.fix ? applyFixes(results, root, L) : null;
  if (o.bom) {
    let version = '0';
    try { version = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8')).version; } catch { /* keep 0 */ }
    const bom = L.scanBom(results.map((r) => ({ id: r.id, pinned: r.pinned, mainSha: r.mainSha, sites: r.sites, codeRepos: r.codeRepos, findings: r.findings })), { tool: 'neurarch', version, timestamp: new Date().toISOString(), serial: `urn:uuid:${randomUUID()}` });
    writeFileSync(o.bom, JSON.stringify(bom, null, 2) + '\n');
  }
  const code = L.scanExitCode([...results.map((r) => r.findings), ...hostedModels.map((h) => h.findings), maLocal]);

  if (o.json) {
    process.stdout.write(JSON.stringify({ files, feed: recorded ? FEED : null, retirementRecord: retirements ? { url: RETIREMENTS, hosts: retirements.hosts } : null, ...(engineNote ? { engineRecord: engineNote } : {}), models: results.map(({ hits, ...r }) => r), ...(hostedModels.length ? { hostedModels } : {}), ...(archivedEngines.length ? { archivedEngines } : {}), ...(notModelled.length ? { launchesNotModelled: notModelled } : {}), ...(fixes ? { fixes } : {}), ...(ma ? { modelaudit: ma } : {}), ...(o.bom ? { bom: o.bom } : {}) }, null, 2) + '\n');
    return code;
  }
  const out = process.stdout;
  const count = (sev) => [...results, ...hostedModels, ...archivedEngines, { findings: maLocal }].reduce((n, r) => n + r.findings.filter((f) => f.severity === sev && f.kind !== 'pin-current').length, 0);
  out.write(`\n  ${c('1', 'neurarch scan')}  ${files} file${files === 1 ? '' : 's'} read, ${results.length} model reference${results.length === 1 ? '' : 's'}, ${c(SEV.high, `${count('high')} high`)}, ${c(SEV.medium, `${count('medium')} medium`)}\n`);
  if (!recorded) out.write(`  ${c('33', 'recorded history unavailable')} (${FEED}); upstream changes since your pin are not listed\n`);
  if (!retirements) out.write(`  ${c('33', 'host retirement record unavailable')} (${RETIREMENTS}); host retirement dates are not listed\n`);
  for (const e of engineNote?.unavailableEngines ?? []) out.write(`  ${c('33', 'engine release record unavailable')} (${ENGINE_RECORDS[e]}); what later ${ENGINE_LABEL[e]} releases changed is not listed\n`);
  for (const r of results) {
    out.write(`\n  ${c('1', r.id)}${r.pinned ? ` @ ${r.pinned.slice(0, 12)}` : c('33', ' (not pinned)')}${r.tracked ? '' : c('2', '  no recorded upstream changes at neurarch.com/changes')}\n`);
    out.write(`  ${c('2', r.sites.slice(0, 4).join(', ') + (r.sites.length > 4 ? ` +${r.sites.length - 4}` : ''))}\n`);
    for (const a of r.adapterChecks ?? []) out.write(`  ${c('2', a.layout ? `adapter on ${a.base}: ${a.layout.modules} target modules, ${a.layout.verdict === 'match' ? 'all present in the base' : a.layout.verdict}${a.engine ? `; served by ${a.engine.name}${a.engine.version ? ' ' + a.engine.version : ''}` : ''}` : `adapter on ${a.base}: tensor names could not be read, so the layout was not checked`)}\n`);
    if (r.defaultSites?.length) out.write(`  ${c('2', `the id is a default value at ${r.defaultSites.slice(0, 3).join(', ')}${r.defaultSites.length > 3 ? ` +${r.defaultSites.length - 3}` : ''}: it loads when the caller passes nothing else`)}\n`);
    for (const f of r.findings) {
      out.write(`    ${c(SEV[f.severity], f.severity.padEnd(6))} ${f.lane.padEnd(8)} ${f.message}\n`);
      if (f.fix) out.write(`    ${' '.repeat(16)}${c('2', 'fix: ' + f.fix)}\n`);
      if (f.url) out.write(`    ${' '.repeat(16)}${c('2', f.url)}\n`);
    }
  }
  for (const a of archivedEngines) {
    out.write(`\n  ${c('1', L.ARCHIVED_ENGINES[a.engine].label)}  ${c('2', a.sites.slice(0, 4).join(', ') + (a.sites.length > 4 ? ` +${a.sites.length - 4}` : ''))}\n`);
    for (const f of a.findings) out.write(`    ${c(SEV[f.severity], f.severity.padEnd(6))} ${f.lane.padEnd(8)} ${f.message}\n    ${' '.repeat(16)}${c('2', 'fix: ' + f.fix)}\n    ${' '.repeat(16)}${c('2', f.url)}\n`);
  }
  if (hostedModels.length) {
    out.write(`\n  ${c('1', 'Hosted API models')}  ${c('2', 'named in the code, with the date their host retires them')}\n`);
    for (const h of hostedModels) {
      out.write(`\n  ${c('1', h.id)}\n  ${c('2', h.sites.slice(0, 4).join(', ') + (h.sites.length > 4 ? ` +${h.sites.length - 4}` : ''))}\n`);
      for (const f of h.findings) {
        out.write(`    ${c(SEV[f.severity], f.severity.padEnd(6))} ${f.lane.padEnd(8)} ${f.message}\n`);
        if (f.fix) out.write(`    ${' '.repeat(16)}${c('2', 'fix: ' + f.fix)}\n`);
        if (f.url) out.write(`    ${' '.repeat(16)}${c('2', f.url)}\n`);
      }
    }
  }
  if (ma) {
    out.write(`\n  ${c('1', 'ModelAudit')}  ${ma.ran ? `${ma.version ? `${ma.version}, ` : ''}${ma.files} file${ma.files === 1 ? '' : 's'} given, ${ma.findings.length} finding${ma.findings.length === 1 ? '' : 's'} (in the security lane, marked modelaudit)` : c('33', `not run (${ma.reason})`)}\n`);
    for (const f of maLocal) out.write(`    ${c(SEV[f.severity], f.severity.padEnd(6))} security ${f.message}\n`);
    for (const n of ma.notChecked) out.write(`    ${c('33', 'not checked')} ${n}\n`);
  }
  if (fixes) {
    out.write(`\n  ${c('1', '--fix')}  ${fixes.edited.length} call site${fixes.edited.length === 1 ? '' : 's'} edited in ${new Set(fixes.edited.map((e) => e.path)).size} file(s)${fixes.skipped.length ? `, ${fixes.skipped.length} left for you` : ''}\n`);
    for (const e of fixes.edited) out.write(`    ${c('32', 'edited')}  ${e.path}:${e.line}  ${e.what}\n`);
    for (const e of fixes.skipped) out.write(`    ${c('33', 'skipped')} ${e.path}:${e.line}  ${e.why}\n`);
    if (fixes.edited.length) out.write(`    ${c('2', 'Review with git diff. The commits are what each repository has on main today, so nothing you run changes now; it just stops changing underneath you.')}\n`);
  }
  if (o.bom) out.write(`\n  ${c('1', '--cyclonedx')}  wrote ${o.bom} (CycloneDX 1.6, ${results.length} model${results.length === 1 ? '' : 's'})\n`);
  out.write(`\n  ${c('2', 'security = code that runs on load or weights that can execute; behavior = what the model receives changed, not a vulnerability.')}\n\n`);
  return code;
}

/**
 * --fix: for each model that runs remote code, add what holds it to the
 * commits upstream has today. Python call sites and shell launch lines only;
 * records (ModelMeta) and env vars are listed for a person, because which
 * call consumes them is not in the file.
 */
function applyFixes(results, root, L) {
  const edited = [];
  const skipped = [];
  const byFile = new Map();
  for (const r of results) {
    if (!r.remoteCode) continue;
    const crossHeld = r.codeRepos.length ? r.codeRepos[0] : null;
    const set = {};
    if (!r.pinned && r.mainSha) set.revision = r.mainSha;
    if (crossHeld && !r.codeRevision && crossHeld.sha) set.codeRevision = crossHeld.sha;
    if (r.codeRepos.length > 1) { for (const h of r.hits) skipped.push({ path: h.path, line: h.line, why: `imports code from ${r.codeRepos.length} repositories; code_revision takes one` }); continue; }
    if (!set.revision && !set.codeRevision) continue;
    for (const h of r.hits) {
      if (h.via === 'record' || h.via === 'env') { skipped.push({ path: h.path, line: h.line, why: `${h.via === 'env' ? 'an env var' : 'a metadata record'}: pass ${set.codeRevision ? `code_revision="${set.codeRevision}"` : `revision="${set.revision}"`} where it is loaded` }); continue; }
      if (h.via === 'default') { skipped.push({ path: h.path, line: h.line, why: `the id is a default value, and a pin written at this call would apply to whatever id a caller passes: pin where ${r.id} is chosen (${[set.revision && `revision="${set.revision}"`, set.codeRevision && `code_revision="${set.codeRevision}"`].filter(Boolean).join(', ')})` }); continue; }
      if (h.pinHint === 'ollama' || h.pinHint === 'nim' || h.pinHint === 'aibrix') { skipped.push({ path: h.path, line: h.line, why: `${h.pinHint === 'ollama' ? 'an Ollama hf.co reference' : h.pinHint === 'nim' ? 'a NIM hf:// source' : "AIBrix's artifactURL"} takes no revision: serve a local copy of one commit instead` }); continue; }
      if (h.edge === 'adapter-base') { skipped.push({ path: h.path, line: h.line, why: `an adapter config: add ${[set.revision && `"revision": "${set.revision}"`].filter(Boolean).join(', ') || 'the base commit'} by hand if that is the commit it was trained on` }); continue; }
      if (h.wrapper) { skipped.push({ path: h.path, line: h.line, why: `${h.api} takes the pin in model_kwargs: add ${[set.revision && `"revision": "${set.revision}"`, set.codeRevision && `"code_revision": "${set.codeRevision}"`].filter(Boolean).join(', ')}` }); continue; }
      if (!byFile.has(h.path)) byFile.set(h.path, []);
      byFile.get(h.path).push({ h, set });
    }
  }
  for (const [path, items] of byFile) {
    const abs = resolve(root, path);
    if (/\.ipynb$/i.test(path)) { for (const { h } of items) skipped.push({ path, line: h.line, why: 'a notebook; edit the cell by hand' }); continue; }
    let src;
    try { src = readFileSync(abs, 'utf8'); } catch { continue; }
    // bottom-up so earlier line numbers stay valid
    for (const { h, set } of items.sort((a, b) => b.h.line - a.h.line)) {
      const r = h.syntax === 'python' ? L.fixPythonCall(src, h.line, h.api, set) : h.syntax === 'shell' ? L.fixShellLine(src, h.line, set) : { skipped: 'YAML: add the revision keys by hand' };
      if ('src' in r) { src = r.src; edited.push({ path, line: h.line, what: [set.revision && 'revision=', set.codeRevision && 'code_revision='].filter(Boolean).join(' and ') }); }
      else if (r.skipped !== 'already holds both') skipped.push({ path, line: h.line, why: r.skipped });
    }
    writeFileSync(abs, src);
  }
  edited.sort((a, b) => a.path.localeCompare(b.path) || a.line - b.line);
  return { edited, skipped };
}
