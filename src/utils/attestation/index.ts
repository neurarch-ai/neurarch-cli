/**
 * A pre-check as a record someone else can verify: an in-toto Statement v1
 * whose subjects are the model's files, named and hashed the way OpenSSF
 * model-transparency (sigstore/model-transparency, Apache-2.0) names and
 * hashes them, so a model signature and a pre-check record are signed over
 * the same digests. Plus a CycloneDX 1.6 ML-BOM fragment carrying the same
 * verdicts as `neurarch:` properties.
 *
 * The entry esbuild bundles into `packages/neurarch-cli/attest.bundle.mjs`
 * (`npm run build:attest-cli`). Pure: no filesystem, no network, no clock. The
 * CLI hashes the files and passes the digests in; sha256 over the digests is
 * injected for the same reason.
 *
 * Determinism is the contract: the same inputs give the same bytes (keys
 * sorted at every level, no timestamp unless one is passed), so a record can
 * be diffed against yesterday's and signed by anything that signs bytes.
 */

/** in-toto Statement v1. */
export const STATEMENT_TYPE = 'https://in-toto.io/Statement/v1';
/**
 * in-toto's own test-result predicate, so any consumer that already reads it
 * (PASSED / WARNED / FAILED, and the three test lists) reads ours on day one.
 * Everything Neurarch-specific sits in one extension field, which the in-toto
 * parsing rules require consumers to ignore when they do not know it.
 */
export const PREDICATE_TYPE = 'https://in-toto.io/attestation/test-result/v0.1';
/** The extension field's name, and the schema that describes the whole statement. */
export const EXTENSION_FIELD = 'neurarchPrecheck';
export const ATTESTATION_SCHEMA_ID = 'https://neurarch.com/schema/precheck-attestation-v1.json';
/** model-transparency's predicate type, recorded so the two records can be joined. */
export const MODEL_SIGNING_PREDICATE_TYPE = 'https://model_signing/signature/v1.0';
/**
 * model-transparency's default ignore list (`hashing.Config`, ignore_git_paths
 * on). Top-level paths relative to the model root; a directory entry ignores
 * everything under it.
 */
export const MT_IGNORE_PATHS = ['.git', '.gitattributes', '.github', '.gitignore'] as const;

export type Sha256Hex = (bytes: Uint8Array) => string;

/** One file of the model, as model-transparency's manifest has it. */
export interface FileDigest {
  /** POSIX path relative to the model root. */
  path: string;
  /** Lowercase hex sha256 of the file's bytes. */
  sha256: string;
}

/** Where the digests came from, and the serialization model-transparency would record for them. */
export interface SubjectSource {
  kind: 'directory' | 'hub' | 'file';
  /** The model name model-transparency uses: the directory (or file) basename, or the repo name. */
  modelName: string;
  /** The Hub repo id, for `hub`. */
  repo?: string;
  /** The commit the Hub digests were read at, for `hub`. */
  revision?: string;
  /** True when a symlink was followed (model-transparency's default refuses them). */
  followedSymlinks?: boolean;
  /** Extra paths left out (the record files themselves when written inside the model directory). */
  extraIgnored?: string[];
  files: FileDigest[];
}

// ── model-transparency's manifest order and root digest ─────────────────────

/** Python's str ordering: by code point, not by UTF-16 unit. */
function cmpCodePoints(a: string, b: string): number {
  const A = Array.from(a);
  const B = Array.from(b);
  for (let i = 0; i < Math.min(A.length, B.length); i++) {
    const x = A[i].codePointAt(0)!;
    const y = B[i].codePointAt(0)!;
    if (x !== y) return x < y ? -1 : 1;
  }
  return A.length - B.length;
}

/**
 * The order model-transparency writes resources in: `sorted()` over
 * `PurePosixPath`, which compares path components, not strings. So `a/b`
 * sorts before `a.txt` ('a' < 'a.txt'), where a plain string sort would put it
 * after ('.' < '/'). The root digest depends on this order.
 */
export function compareManifestPaths(a: string, b: string): number {
  const A = a.split('/');
  const B = b.split('/');
  for (let i = 0; i < Math.min(A.length, B.length); i++) {
    const c = cmpCodePoints(A[i], B[i]);
    if (c !== 0) return c;
  }
  return A.length - B.length;
}

const HEX = /^[0-9a-f]{64}$/;

function hexToBytes(hex: string): Uint8Array {
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  return out;
}

/** True when `path` is one model-transparency leaves out by default. */
export function isIgnoredByDefault(path: string): boolean {
  const top = path.split('/')[0];
  return (MT_IGNORE_PATHS as readonly string[]).includes(top);
}

/** Files in model-transparency's order, ignored paths removed, digests checked. */
export function manifestFiles(files: FileDigest[], extraIgnored: string[] = []): FileDigest[] {
  const seen = new Set<string>();
  const out: FileDigest[] = [];
  for (const f of files) {
    const p = f.path.replace(/^\.\//, '');
    if (!p || p.startsWith('/') || p.split('/').includes('..')) throw new Error(`not a path relative to the model root: ${f.path}`);
    if (isIgnoredByDefault(p) || extraIgnored.includes(p)) continue;
    const d = f.sha256.toLowerCase();
    if (!HEX.test(d)) throw new Error(`not a sha256 hex digest for ${p}: ${f.sha256}`);
    if (seen.has(p)) throw new Error(`duplicate path in the manifest: ${p}`);
    seen.add(p);
    out.push({ path: p, sha256: d });
  }
  return out.sort((a, b) => compareManifestPaths(a.path, b.path));
}

/**
 * model-transparency's subject digest: sha256 over the raw bytes of every
 * resource digest, in manifest order (`signing.Payload`). The same model
 * signed with `model_signing sign` carries this digest as its one subject.
 */
export function modelRootDigest(files: FileDigest[], sha256: Sha256Hex): string {
  const sorted = manifestFiles(files);
  const buf = new Uint8Array(sorted.length * 32);
  sorted.forEach((f, i) => buf.set(hexToBytes(f.sha256), i * 32));
  return sha256(buf);
}

// ── Canonical JSON ──────────────────────────────────────────────────────────

/** Keys sorted at every level, undefined dropped, 2-space indent, trailing newline. */
export function canonicalJson(value: unknown): string {
  const norm = (v: unknown): unknown => {
    if (v === null || typeof v !== 'object') {
      if (typeof v === 'number' && !Number.isFinite(v)) return null;
      return v;
    }
    if (Array.isArray(v)) return v.map((x) => (x === undefined ? null : norm(x)));
    const o: Record<string, unknown> = {};
    for (const k of Object.keys(v as Record<string, unknown>).sort()) {
      const x = (v as Record<string, unknown>)[k];
      if (x !== undefined) o[k] = norm(x);
    }
    return o;
  };
  return JSON.stringify(norm(value), null, 2) + '\n';
}

/** A number at a fixed precision, so a float's last digit cannot make two records differ. */
const round = (x: unknown, digits = 3): number | undefined =>
  typeof x === 'number' && Number.isFinite(x) ? Number(x.toFixed(digits)) : undefined;

// ── What a run concluded ────────────────────────────────────────────────────

export type Severity = 'block' | 'warn' | 'info';

/** A finding as the policy adapters normalise it (`<checker>/<rule>`). */
export interface RecordFinding {
  checker: string;
  rule: string;
  severity: Severity;
  title: string;
  /** The level after `.neurarch.yml`, when a policy ran. */
  effective?: Severity | 'off';
  /** True when this finding set the exit code (policy ran). */
  gates?: boolean;
  waived?: boolean;
  baseline?: 'new' | 'existing';
}

/** What the CLI hands over at exit: the same object the policy layer reads. */
export interface RunRecord {
  command: 'check' | 'layout' | 'serve-check' | 'policy-apply';
  model?: string;
  gpu?: string;
  engine?: string;
  params?: number;
  lint?: unknown[];
  layout?: { checked?: string[]; findings?: Array<{ rule: string; severity: string }>; resolved?: Record<string, unknown> } & Record<string, unknown>;
  serve?: { checked?: string[]; findings?: Array<{ rule: string; severity: string }>; resolved?: Record<string, unknown> } & Record<string, unknown>;
  dataFit?: { checked?: string[]; findings?: Array<{ severity: string }> } & Record<string, unknown>;
  /** The layout as asked (`readLayout`'s output): tp, pp, dp, cp, ep. */
  layoutSpec?: Record<string, unknown>;
  cost?: Record<string, unknown> | null;
  inference?: Record<string, unknown> | null;
  change?: { gate?: { ok?: boolean } } & Record<string, unknown> | null;
}

export type Verdict = 'pass' | 'warn' | 'block';

const verdictOf = (fs: Array<{ severity: string }> | undefined): Verdict =>
  (fs ?? []).some((f) => f.severity === 'block') ? 'block' : (fs ?? []).some((f) => f.severity === 'warn') ? 'warn' : 'pass';

const cardGb = (name: unknown): number => {
  const m = /(\d+(?:\.\d+)?)\s*GB/i.exec(String(name ?? ''));
  return m ? Number(m[1]) : Number.POSITIVE_INFINITY;
};

/** The verdicts a reader of the record looks for first, each from the report that computed it. */
export function summarizeVerdicts(run: RunRecord): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  if (run.params != null) out.params = { derived: run.params };
  const c = run.cost;
  if (c && typeof c === 'object') {
    out.training = {
      peakGb: round(c.peakGb),
      upperGb: round(c.peakGbUpper),
      // The conservative pick (upper bound x headroom), then the point estimate's.
      smallestCard: (c.smallestSafeGpu as string | null | undefined) ?? null,
      smallestCardAtEstimate: (c.smallestFitGpu as string | null | undefined) ?? (c.fitsGpu as string | null | undefined) ?? null,
      seqLen: c.seqLen ?? undefined,
      attention: c.attention ?? undefined,
      estCostUsd: round(c.estCostUsd, 2),
    };
  }
  const ip = run.inference;
  if (ip && typeof ip === 'object') {
    const fits = Array.isArray(ip.fits) ? (ip.fits as Array<{ gpu: string; fits: boolean }>) : [];
    const smallest = fits.filter((g) => g.fits).sort((a, b) => cardGb(a.gpu) - cardGb(b.gpu))[0];
    out.inference = {
      peakGb: round(ip.peakGb),
      smallestCard: smallest ? smallest.gpu : null,
      batch: ip.batch ?? undefined, promptTokens: ip.promptTokens ?? undefined, genTokens: ip.genTokens ?? undefined, precision: ip.precision ?? undefined,
    };
  }
  if (run.serve) {
    const r = (run.serve.resolved ?? {}) as Record<string, unknown>;
    out.serve = {
      verdict: verdictOf(run.serve.findings),
      engine: run.engine ?? (run.serve.engine as string | undefined),
      engineVersion: r.engineVersion ?? null,
      engineVersionAssumed: r.engineVersionAssumed ?? undefined,
      gpu: r.gpu ?? null, gpus: r.gpus ?? undefined, tp: r.tp ?? undefined, pp: r.pp ?? undefined, dp: r.dp ?? undefined,
    };
  }
  if (run.layout) {
    const r = (run.layout.resolved ?? {}) as Record<string, unknown>;
    const L = (run.layoutSpec ?? {}) as Record<string, unknown>;
    out.layout = {
      verdict: verdictOf(run.layout.findings),
      tp: L.tp ?? undefined, pp: L.pp ?? undefined, dp: L.dp ?? undefined, cp: L.cp ?? undefined, ep: L.ep ?? undefined,
      gpu: r.gpu ?? null, worldSize: r.worldSize ?? undefined,
    };
  }
  if (run.dataFit) out.dataFit = { verdict: verdictOf(run.dataFit.findings) };
  if (run.change && typeof run.change === 'object') out.change = { gate: run.change.gate?.ok ? 'approved' : 'refused' };
  return out;
}

/** test-result's three lists. Rule ids are the policy layer's, so a waiver and a record name a rule the same way. */
export function testLists(run: RunRecord, findings: RecordFinding[]): { passed: string[]; warned: string[]; failed: string[] } {
  const failed = new Set<string>();
  const warned = new Set<string>();
  for (const f of findings) {
    const level = f.effective ?? f.severity;
    if (level === 'off' || level === 'info') continue;
    const gates = f.gates ?? level === 'block';
    if (level === 'block' && gates) failed.add(f.rule);
    else warned.add(f.rule); // a warning, a waived block, or a block the baseline already had
  }
  const passed = new Set<string>();
  // `data-fit` names its checks in words ("sequence length"); a test name is a slug.
  const slug = (c: string) => c.trim().toLowerCase().replace(/[^a-z0-9_.:-]+/g, '-');
  const ran = (ns: string, checked: string[] | undefined) => {
    if (checked && checked.length) for (const c of checked) passed.add(`${ns}/${slug(c)}`);
    else passed.add(ns);
  };
  if (run.layout) ran('layout', run.layout.checked);
  if (run.serve) ran('serve', run.serve.checked);
  if (run.dataFit) ran('data-fit', run.dataFit.checked);
  if (run.lint) ran('lint', undefined);
  if (run.cost) ran('memory', ['training-peak']);
  if (run.inference) ran('memory', ['inference-peak']);
  if (run.change) ran('change', ['gate']);
  // A check is a pass only when nothing it could have produced came back. The
  // checkers name a finding and the check that raised it differently
  // (`layout/stage-imbalance` comes from the `stage-balance` check), so a
  // finding removes every check sharing its first word: it under-claims
  // passes and never claims one a finding contradicts.
  const stem = (r: string) => r.split('-')[0];
  for (const r of [...failed, ...warned]) {
    for (const p of [...passed]) if (p === r || stem(p) === stem(r) || p === r.split('/')[0]) passed.delete(p);
  }
  for (const r of failed) warned.delete(r);
  const sort = (s: Set<string>) => [...s].sort();
  return { passed: sort(passed), warned: sort(warned), failed: sort(failed) };
}

export type Result = 'PASSED' | 'WARNED' | 'FAILED';

/** FAILED whenever the run exited non-zero: the record cannot pass what the gate refused. */
export function resultOf(exitCode: number, lists: { warned: string[]; failed: string[] }): Result {
  if (exitCode !== 0 || lists.failed.length) return 'FAILED';
  return lists.warned.length ? 'WARNED' : 'PASSED';
}

// ── The statement ───────────────────────────────────────────────────────────

/** in-toto ResourceDescriptor (the fields we use). */
export interface ResourceDescriptor {
  name?: string;
  uri?: string;
  digest?: Record<string, string>;
  downloadLocation?: string;
  mediaType?: string;
  annotations?: Record<string, unknown>;
}

export interface AttestInput {
  run: RunRecord;
  /** The exit code the CLI is about to return (after the policy, when one ran). */
  exitCode: number;
  findings: RecordFinding[];
  subject: SubjectSource;
  /** The CLI and the files whose tables decided the verdict, with their digests. */
  tool: { name: string; version: string; files: FileDigest[] };
  /** The command line after the record flags were removed. */
  argv: string[];
  /** `.neurarch.yml` and `--source`, when the run read them. */
  inputs?: Array<{ role: 'policy' | 'source'; path: string; sha256: string }>;
  /** Only when passed (`--attest-time`); never read from the clock. */
  time?: string;
  /** Only when passed (`--attest-url`), e.g. the CI run. */
  url?: string;
  sha256: Sha256Hex;
}

export interface Statement {
  _type: typeof STATEMENT_TYPE;
  subject: ResourceDescriptor[];
  predicateType: typeof PREDICATE_TYPE;
  predicate: Record<string, unknown>;
}

export function buildStatement(input: AttestInput): Statement {
  const s = input.subject;
  const files = manifestFiles(s.files, s.extraIgnored ?? []);
  if (!files.length) throw new Error('no files to attest: the subject has no digests');
  const root = modelRootDigest(files, input.sha256);
  const lists = testLists(input.run, input.findings);
  const result = resultOf(input.exitCode, lists);
  const ignorePaths = [...MT_IGNORE_PATHS, ...(s.extraIgnored ?? [])].sort();

  const subject: ResourceDescriptor[] = [
    // model-transparency's subject, byte for byte: the model name and the root digest.
    { name: s.modelName, digest: { sha256: root } },
    // Then every file, so `gh attestation verify config.json` finds the record by the file's own digest.
    ...files.map((f) => ({ name: f.path, digest: { sha256: f.sha256 } })),
  ];

  const configuration: ResourceDescriptor[] = [
    { name: input.tool.name, uri: `pkg:npm/${input.tool.name}@${input.tool.version}` },
    ...[...input.tool.files].sort((a, b) => compareManifestPaths(a.path, b.path)).map((f) => ({ name: `${input.tool.name}/${f.path}`, digest: { sha256: f.sha256 } })),
    ...[...(input.inputs ?? [])].sort((a, b) => (a.role + a.path < b.role + b.path ? -1 : 1)).map((i) => ({ name: i.path, digest: { sha256: i.sha256 }, annotations: { role: i.role } })),
  ];

  const findings = [...input.findings]
    .map((f) => ({
      rule: f.rule, checker: f.checker, severity: f.severity, title: f.title,
      effective: f.effective, gates: f.gates, waived: f.waived || undefined, baseline: f.baseline,
    }))
    .sort((a, b) => (a.rule === b.rule ? (a.title < b.title ? -1 : a.title > b.title ? 1 : 0) : a.rule < b.rule ? -1 : 1));

  const ext = {
    schema: ATTESTATION_SCHEMA_ID,
    command: input.run.command,
    model: input.run.model,
    argv: input.argv,
    tool: { name: input.tool.name, version: input.tool.version },
    exitCode: input.exitCode,
    verdicts: summarizeVerdicts(input.run),
    findings,
    subjectSource: {
      kind: s.kind,
      modelName: s.modelName,
      repo: s.repo,
      revision: s.revision,
      // What model-transparency would write as `serialization`, so its
      // manifest can be rebuilt from this record and the root compared.
      serialization: { method: 'files', hash_type: 'sha256', allow_symlinks: !!s.followedSymlinks, ignore_paths: ignorePaths },
      modelSigningPredicateType: MODEL_SIGNING_PREDICATE_TYPE,
      rootDigest: { sha256: root },
      files: files.length,
    },
    time: input.time,
  };

  return {
    _type: STATEMENT_TYPE,
    subject,
    predicateType: PREDICATE_TYPE,
    predicate: {
      result,
      configuration,
      url: input.url,
      passedTests: lists.passed,
      warnedTests: lists.warned,
      failedTests: lists.failed,
      [EXTENSION_FIELD]: ext,
    },
  };
}

// ── CycloneDX 1.6 ML-BOM fragment ───────────────────────────────────────────

export const CYCLONEDX_SPEC_VERSION = '1.6';

/**
 * The `neurarch:` properties, one place, so the registration text and the
 * emitter cannot name a property two ways. Names follow the property taxonomy
 * ABNF: lower-case namespace segments, names of [A-Za-z0-9_-].
 */
export const NEURARCH_PROPERTIES = {
  'neurarch:precheck:result': 'PASSED, WARNED or FAILED: the in-toto test-result value of the same run.',
  'neurarch:precheck:command': 'Which pre-check ran: check, layout, serve-check or policy-apply.',
  'neurarch:precheck:tool_version': 'The neurarch CLI version that produced the values.',
  'neurarch:subject:root_sha256': 'model-transparency root digest over the model files (the subject of a model_signing signature).',
  'neurarch:subject:revision': 'Hub commit the file digests were read at, when the model came from the Hugging Face Hub.',
  'neurarch:params:derived': 'Parameter count derived from config.json alone.',
  'neurarch:training:peak_gb': 'Predicted training peak memory in GB for one unsharded copy (derived from the config, not measured).',
  'neurarch:training:peak_upper_gb': 'The training peak times the held-out calibration multiplier.',
  'neurarch:training:smallest_card': 'Smallest listed card that holds the upper-bound training peak with 1.15x headroom.',
  'neurarch:inference:peak_gb': 'Predicted inference peak (weights plus KV cache) in GB.',
  'neurarch:inference:smallest_card': 'Smallest listed card that holds the inference peak with headroom.',
  'neurarch:serve:verdict': 'pass, warn or block: whether the serving launch is predicted to start and hold what it promises.',
  'neurarch:serve:engine': 'vllm, sglang or llamacpp.',
  'neurarch:serve:engine_version': 'The engine release whose defaults and tables were applied.',
  'neurarch:layout:verdict': 'pass, warn or block: whether the TP / PP / DP split is legal and balanced.',
  'neurarch:layout:tp_pp_dp': 'The parallel split checked, as TPxPPxDP.',
} as const;
export type NeurarchProperty = keyof typeof NEURARCH_PROPERTIES;

export interface BomInput {
  statement: Statement;
  /** Package URL for the model when it is on the Hub (`pkg:huggingface/<org>/<name>@<commit>`). */
  purl?: string;
  time?: string;
}

/**
 * One component of type `machine-learning-model` with the verdicts as
 * properties. A fragment: meant to be merged into a BOM a tool like cdxgen
 * already produces, but a valid CycloneDX 1.6 document on its own.
 */
export function buildCycloneDx(input: BomInput): Record<string, unknown> {
  const st = input.statement;
  const ext = st.predicate[EXTENSION_FIELD] as {
    command: string; tool: { name: string; version: string }; verdicts: Record<string, Record<string, unknown>>;
    subjectSource: { modelName: string; repo?: string; revision?: string; rootDigest: { sha256: string } };
  };
  const v = ext.verdicts;
  const props: Array<[NeurarchProperty, unknown]> = [
    ['neurarch:precheck:result', st.predicate.result],
    ['neurarch:precheck:command', ext.command],
    ['neurarch:precheck:tool_version', ext.tool.version],
    ['neurarch:subject:root_sha256', ext.subjectSource.rootDigest.sha256],
    ['neurarch:subject:revision', ext.subjectSource.revision],
    ['neurarch:params:derived', v.params?.derived],
    ['neurarch:training:peak_gb', v.training?.peakGb],
    ['neurarch:training:peak_upper_gb', v.training?.upperGb],
    ['neurarch:training:smallest_card', v.training?.smallestCard],
    ['neurarch:inference:peak_gb', v.inference?.peakGb],
    ['neurarch:inference:smallest_card', v.inference?.smallestCard],
    ['neurarch:serve:verdict', v.serve?.verdict],
    ['neurarch:serve:engine', v.serve?.engine],
    ['neurarch:serve:engine_version', v.serve?.engineVersion],
    ['neurarch:layout:verdict', v.layout?.verdict],
    ['neurarch:layout:tp_pp_dp', v.layout ? [v.layout.tp ?? 1, v.layout.pp ?? 1, v.layout.dp ?? 1].join('x') : undefined],
  ];
  const properties = props
    .filter(([, value]) => value !== undefined && value !== null && value !== '')
    .map(([name, value]) => ({ name, value: String(value) }))
    .sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));

  const name = ext.subjectSource.repo ?? ext.subjectSource.modelName;
  const ref = `model:${name}`;
  const component: Record<string, unknown> = {
    type: 'machine-learning-model',
    'bom-ref': ref,
    name,
    ...(ext.subjectSource.revision ? { version: ext.subjectSource.revision } : {}),
    ...(input.purl ? { purl: input.purl } : {}),
    properties,
  };
  // The files, each as a `file` component under the model, so a BOM consumer
  // matches the same digests the in-toto subjects carry.
  const files = st.subject.slice(1).map((s) => ({
    type: 'file',
    'bom-ref': `${ref}#${s.name}`,
    name: s.name!,
    hashes: [{ alg: 'SHA-256', content: s.digest!.sha256 }],
  }));
  if (files.length) component.components = files;

  return {
    bomFormat: 'CycloneDX',
    specVersion: CYCLONEDX_SPEC_VERSION,
    version: 1,
    metadata: {
      ...(input.time ? { timestamp: input.time } : {}),
      tools: { components: [{ type: 'application', name: ext.tool.name, version: ext.tool.version }] },
    },
    components: [component],
  };
}

/** `pkg:huggingface/<org>/<name>@<commit>`, the purl type cdxgen and the purl spec use for Hub models. */
export function huggingfacePurl(repo: string, revision?: string): string {
  const [ns, ...rest] = repo.split('/');
  const enc = (x: string) => encodeURIComponent(x);
  const path = rest.length ? `${enc(ns)}/${rest.map(enc).join('/')}` : enc(ns);
  return `pkg:huggingface/${path}${revision ? `@${enc(revision)}` : ''}`;
}

/** The subjects in shasum format, which `actions/attest` reads as `subject-checksums`. */
export function checksumsFor(st: Statement): string {
  return st.subject.map((s) => `${s.digest!.sha256}  ${s.name}`).join('\n') + '\n';
}
