/**
 * ModelAudit (github.com/promptfoo/modelaudit, MIT) as an optional second
 * reader for the security lane of `neurarch scan` and `neurarch gate`.
 *
 * Our own security lane reads the Hub's file list: pickle-only weights,
 * remote code that is unpinned or lives in another repository. It never opens
 * a weight file. ModelAudit does: it reads pickle opcodes, archives, Jinja2
 * templates and about forty other formats statically. When it is installed and
 * asked for, the CLI runs it as a child process over files already on this
 * machine and this module turns its JSON report into our findings, labelled
 * `source: 'modelaudit'`, next to ours rather than in place of them.
 *
 * Three rules hold here and are pinned by modelAudit.test.ts:
 *   - nothing is sent anywhere on our behalf: OPENAI_* is stripped from the
 *     child's environment, `--no-triage` is passed, and telemetry is turned off;
 *   - a coverage limit ModelAudit reports (an analysis it could not finish, a
 *     hidden pickle it could not rule out) is a "not checked" line, never a pass;
 *   - a run that did not happen, or a report that cannot be read, is absent.
 *
 * Pure: the CLI (packages/neurarch-cli/bin/modelaudit.mjs) owns the process.
 */

/** One file handed to ModelAudit, and how to name it in a finding. */
export interface ModelAuditTarget {
  /** The absolute path ModelAudit is given (for a Hub cache file, the blob the snapshot links to). */
  path: string;
  /** What a person reads: a repo-relative path, or the file's name in the model repository. */
  file: string;
  /** The Hub model the file belongs to, when it came from the local cache at the pinned commit. */
  model?: string;
  /** The commit of that model the file is at. */
  at?: string;
}

export interface ModelAuditFinding {
  source: 'modelaudit';
  lane: 'security';
  severity: 'high' | 'medium';
  kind: string;
  message: string;
  file: string;
  model?: string;
  /** ModelAudit's rule code, when it gave one. */
  rule?: string;
}

export interface ModelAuditReading {
  findings: ModelAuditFinding[];
  /** Coverage limits and unreadable results, one sentence each. */
  notChecked: string[];
  /** Files ModelAudit says it scanned. */
  filesScanned: number | null;
}

/** Variables that must not reach the child: OPENAI_API_KEY switches on ModelAudit's advisory triage, which sends findings and document text to OpenAI. */
const STRIP = /^(OPENAI_|AZURE_OPENAI_)|^MODELAUDIT_TRIAGE_/;

/** The child's environment: ours without any OpenAI credential, with ModelAudit's telemetry off. */
export function modelAuditEnv(env: Record<string, string | undefined>): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(env)) if (v != null && !STRIP.test(k)) out[k] = v;
  out.PROMPTFOO_DISABLE_TELEMETRY = '1';
  out.NO_ANALYTICS = '1';
  return out;
}

/** The argument list. `--no-triage` keeps the scan local even if a key slipped through; `triage: false` drops the flag for a release that predates it (the key is stripped either way). */
export function modelAuditArgs(paths: string[], opts: { timeoutSeconds: number; triageFlag?: boolean }): string[] {
  return ['scan', '--format', 'json', '--no-cache', '--timeout', String(Math.max(1, Math.round(opts.timeoutSeconds))), ...(opts.triageFlag === false ? [] : ['--no-triage']), '--', ...paths];
}

/** The JSON object in ModelAudit's stdout. It prints the report alone with --format json; a stray line before it is tolerated. */
export function parseModelAuditJson(stdout: string): Record<string, unknown> | null {
  const s = stdout.indexOf('{');
  const e = stdout.lastIndexOf('}');
  if (s < 0 || e <= s) return null;
  try {
    const v = JSON.parse(stdout.slice(s, e + 1));
    return v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
  } catch { return null; }
}

type Obj = Record<string, unknown>;
const isObj = (v: unknown): v is Obj => !!v && typeof v === 'object' && !Array.isArray(v);
const sevOf = (v: unknown) => (typeof v === 'string' ? v.toLowerCase().split('.').pop() : undefined);
const str = (v: unknown) => (typeof v === 'string' && v.trim() ? v.trim() : undefined);

/** Why a record or metadata block says the scan did not cover everything, or null. Mirrors ModelAudit's own `_details_have_incomplete_coverage`. */
function incompleteWhy(d: unknown, depth = 0): string | null {
  if (!isObj(d)) return null;
  const reasons = Array.isArray(d.scan_outcome_reasons) ? d.scan_outcome_reasons.filter((r) => typeof r === 'string' && r) : typeof d.scan_outcome_reasons === 'string' && d.scan_outcome_reasons ? [d.scan_outcome_reasons] : [];
  const reason = str(d.scan_outcome_reason);
  const said = str(d.scan_outcome_message);
  if (d.scan_outcome === 'inconclusive' || d.analysis_incomplete === true || reason || reasons.length) {
    return said ?? ([reason, ...reasons].filter(Boolean).join(', ') || 'analysis incomplete');
  }
  if (d.hidden_pickle_coverage === 'inconclusive') return 'a pickle hidden in raw tensor bytes could not be ruled out (hidden_pickle_coverage: inconclusive)';
  if (depth >= 4) return null;
  const nested = Array.isArray(d.findings) ? d.findings : isObj(d.findings) ? [d.findings] : [];
  for (const f of nested) {
    const w = incompleteWhy(f, depth + 1) ?? (isObj(f) ? incompleteWhy(f.details, depth + 1) : null);
    if (w) return w;
  }
  return null;
}

/** ModelAudit exempts a skipped CVE check whose only gap is that the runtime's version is unknown here; so do we. */
const runtimeVersionSkip = (r: Obj) => {
  const d = r.details;
  return sevOf(r.status) === 'skipped' && isObj(d) && d.runtime_version_known === false && d.runtime_cve_version_gate === 'local_environment_only';
};

/**
 * Turns a ModelAudit JSON report into findings and "not checked" lines.
 * critical is high and warning is medium; info and debug are not folded in,
 * because they are not security findings in ModelAudit's own exit code either.
 */
export function readModelAuditReport(report: unknown, targets: ModelAuditTarget[]): ModelAuditReading {
  if (!isObj(report)) return { findings: [], notChecked: ['ModelAudit gave no report that could be read, so nothing it checks was checked.'], filesScanned: null };
  const byLongest = [...targets].sort((a, b) => b.path.length - a.path.length);
  const targetOf = (loc: string | undefined) => (loc ? byLongest.find((t) => loc === t.path || loc.startsWith(t.path + ' ') || loc.startsWith(t.path + ':') || loc.startsWith(t.path + '/') || loc.startsWith(t.path + '(')) : undefined);
  const where = (loc: string | undefined) => {
    const t = targetOf(loc);
    if (!t) return { file: loc ?? 'an unnamed file' };
    const rest = loc!.slice(t.path.length).replace(/^[:/]/, '').trim();
    const name = t.model ? `${t.model}@${(t.at ?? '').slice(0, 12)}: ${t.file}` : t.file;
    return { file: rest ? `${name} ${/^\(.*\)$/.test(rest) ? rest : `(${rest})`}` : name, model: t.model };
  };
  const locOf = (r: Obj) => str(r.location) ?? (isObj(r.details) ? str(r.details.path) ?? str(r.details.file) : undefined);

  const findings: ModelAuditFinding[] = [];
  const seen = new Set<string>();
  for (const r of Array.isArray(report.issues) ? report.issues : []) {
    if (!isObj(r)) continue;
    const sev = sevOf(r.severity);
    if (sev !== 'critical' && sev !== 'warning') continue;
    const rule = str(r.rule_code) ?? str(r.type);
    const w = where(locOf(r));
    const msg = str(r.message) ?? 'issue';
    const key = `${rule}|${msg}|${w.file}`;
    if (seen.has(key)) continue;
    seen.add(key);
    findings.push({ source: 'modelaudit', lane: 'security', severity: sev === 'critical' ? 'high' : 'medium', kind: `modelaudit:${rule ?? 'issue'}`, message: `ModelAudit${rule ? ` ${rule}` : ''}: ${msg} (${w.file})${str(r.why) ? `. ${str(r.why)}` : ''}`, file: w.file, ...(w.model ? { model: w.model } : {}), ...(rule ? { rule } : {}) });
  }

  const notChecked: string[] = [];
  const gap = (file: string, why: string) => { const s = `ModelAudit could not fully check ${file}: ${why}.`.replace(/\.\.$/, '.'); if (!notChecked.includes(s)) notChecked.push(s); };
  for (const list of [report.issues, report.checks]) for (const r of Array.isArray(list) ? list : []) {
    if (!isObj(r) || runtimeVersionSkip(r)) continue;
    const why = incompleteWhy(r.details);
    if (why) gap(where(locOf(r)).file, why);
  }
  if (isObj(report.file_metadata)) for (const [p, m] of Object.entries(report.file_metadata)) {
    const why = incompleteWhy(m) ?? (isObj(m) && m.scanner_reported_failure === true ? 'its scanner reported a failure' : null);
    if (why) gap(where(p).file, why);
  }
  // A scan ModelAudit calls unsuccessful with no gap named and no security finding to explain it is still not a pass.
  if (report.success === false && !notChecked.length && !findings.length) notChecked.push('ModelAudit reported its scan as unsuccessful without naming the file; treat what it scans as not checked.');
  const filesScanned = typeof report.files_scanned === 'number' ? report.files_scanned : null;
  if (filesScanned === 0 && targets.length) notChecked.push(`ModelAudit scanned none of the ${targets.length} file${targets.length === 1 ? '' : 's'} it was given.`);
  return { findings, notChecked, filesScanned };
}

/** Files under the scanned paths that ModelAudit reads and our own scan does not open: weights, archives, chat templates. */
export const MODEL_ARTIFACT = /(\.(pkl|pickle|pt|pth|bin|ckpt|safetensors|gguf|ggml|onnx|h5|hdf5|keras|pb|tflite|joblib|dill|npy|npz|msgpack|flax|mar|nemo|pdparams|params|ptl|llamafile|7z)|(^|\/)(tokenizer_config\.json|chat_template\.jinja|chat_template\.json))$/i;

/** Where `huggingface_hub` keeps its cache, read the way it reads it. */
export function hubCacheDir(env: Record<string, string | undefined>, home: string): string {
  if (env.HF_HUB_CACHE) return env.HF_HUB_CACHE;
  if (env.HUGGINGFACE_HUB_CACHE) return env.HUGGINGFACE_HUB_CACHE;
  return `${env.HF_HOME ?? `${env.XDG_CACHE_HOME ?? `${home}/.cache`}/huggingface`}/hub`;
}

/** The cache folder of one model repository. */
export const hubRepoFolder = (id: string) => `models--${id.split('/').join('--')}`;
