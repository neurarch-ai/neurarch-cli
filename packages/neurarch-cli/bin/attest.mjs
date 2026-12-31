/**
 * `--attest <out.json>` and `--cyclonedx <out.json>` on every pre-check: the
 * run as a record someone else can verify. This file is the CLI's glue
 * (files, hashing, the Hub); what goes in the record is decided in
 * src/utils/attestation/ through attest.bundle.mjs.
 *
 *   neurarch layout <id> ... --attest precheck.intoto.json [--cyclonedx precheck.cdx.json]
 *       [--model-dir ./checkpoint] [--attest-url <ci run url>] [--attest-time 2026-10-18T00:00:00Z]
 *
 * The subjects are the model's files, named and hashed the way OpenSSF
 * model-transparency names and hashes them: `--model-dir` hashes a local
 * copy; otherwise a Hub id is read at the commit `main` points to (LFS files
 * by their recorded sha256, the rest downloaded and hashed); otherwise a graph
 * file is its own subject. Nothing here reads the clock: a time appears only
 * when `--attest-time` gives one, so two runs over the same inputs write the
 * same bytes.
 */
import { createHash } from 'node:crypto';
import { createReadStream, readFileSync, writeFileSync, readdirSync, lstatSync, statSync, existsSync } from 'node:fs';
import { basename, dirname, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const PKG = join(HERE, '..');
const VALUED = ['--attest', '--cyclonedx', '--attest-time', '--attest-url', '--model-dir'];
/** The files whose code and tables decide a verdict; their digests go in the record. */
const TOOL_FILES = ['bin/neurarch.mjs', 'bin/policy.mjs', 'bin/attest.mjs', 'engine.bundle.mjs', 'policy.bundle.mjs', 'attest.bundle.mjs'];
const RFC3339 = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})$/;

let bundle;
const lib = async () => (bundle ??= await import('../attest.bundle.mjs'));
const posix = (p) => p.split(sep).join('/');
const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');
const toolVersion = () => { try { return JSON.parse(readFileSync(join(PKG, 'package.json'), 'utf8')).version; } catch { return '0.0.0'; } };
const say = (s) => process.stderr.write((process.stderr.isTTY && !process.env.NO_COLOR ? `\x1b[2m${s}\x1b[0m` : s) + '\n');
const fail = (s) => { process.stderr.write(`neurarch: ${s}\n`); process.exit(2); };

/** Pull the record flags out of argv (in place). Exits 2 on a flag that cannot be used. */
export function setup(args) {
  const o = {};
  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === '--') break; // serve-check: everything after is the launch command
    const eq = /^(--[a-z-]+)=(.*)$/.exec(a);
    if (eq && VALUED.includes(eq[1])) { o[eq[1].slice(2)] = eq[2]; args.splice(i--, 1); continue; }
    if (VALUED.includes(a)) {
      if (args[i + 1] == null || args[i + 1] === '--') fail(`${a} needs a value`);
      o[a.slice(2)] = args[i + 1]; args.splice(i--, 2);
    }
  }
  o.active = !!(o.attest || o.cyclonedx);
  if (!o.active && (o['model-dir'] || o['attest-time'] || o['attest-url'])) fail('--model-dir, --attest-time and --attest-url only apply with --attest or --cyclonedx');
  if (o['attest-time'] && !RFC3339.test(o['attest-time'])) fail(`--attest-time ${o['attest-time']}: give an RFC 3339 time, e.g. 2026-10-18T00:00:00Z`);
  if (o['model-dir'] && !(existsSync(o['model-dir']) && statSync(o['model-dir']).isDirectory())) fail(`--model-dir ${o['model-dir']}: not a directory`);
  if (o.active && args[0] && ['oom', 'rightsize'].includes(args[0])) fail(`--attest and --cyclonedx are for check, layout, serve-check and policy apply; ${args[0]} has no model verdict to record`);
  return o;
}

async function hashFile(p) {
  const h = createHash('sha256');
  await new Promise((res, rej) => createReadStream(p).on('data', (d) => h.update(d)).on('end', res).on('error', rej));
  return h.digest('hex');
}

/** Every file under `root`, as model-transparency walks it: posix paths relative to the root. */
async function directorySubject(root, outputs, isIgnored) {
  const abs = resolve(root);
  const files = [];
  let followed = false;
  const walk = async (dir) => {
    for (const e of readdirSync(dir, { withFileTypes: true }).sort((a, b) => (a.name < b.name ? -1 : 1))) {
      const full = join(dir, e.name);
      const rel = posix(relative(abs, full));
      if (isIgnored(rel)) continue;
      let st = lstatSync(full);
      if (st.isSymbolicLink()) { followed = true; st = statSync(full); }
      if (st.isDirectory()) await walk(full);
      else if (st.isFile()) files.push({ path: rel, sha256: await hashFile(full) });
    }
  };
  await walk(abs);
  const extraIgnored = outputs.map((p) => posix(relative(abs, resolve(p)))).filter((r) => !r.startsWith('..') && files.some((f) => f.path === r));
  return { kind: 'directory', modelName: basename(abs), followedSymlinks: followed || undefined, extraIgnored: extraIgnored.length ? extraIgnored.sort() : undefined, files: files.filter((f) => !extraIgnored.includes(f.path)) };
}

/** A Hub repo at the commit `main` points to. LFS files by their recorded sha256; the rest downloaded. */
async function hubSubject(repo, isIgnored) {
  const token = process.env.HF_TOKEN?.trim();
  const headers = token ? { Authorization: `Bearer ${token}` } : {};
  const get = async (url) => {
    const r = await fetch(url, { headers, signal: AbortSignal.timeout(30_000) });
    if (!r.ok) throw new Error(`${url} answered ${r.status}${r.status === 401 || r.status === 403 ? ' (set HF_TOKEN for a gated repo)' : ''}`);
    return r;
  };
  const enc = (p) => p.split('/').map(encodeURIComponent).join('/');
  const rev = (await (await get(`https://huggingface.co/api/models/${enc(repo)}/revision/main`)).json()).sha;
  if (!/^[0-9a-f]{40}$/.test(rev ?? '')) throw new Error(`no commit for ${repo}`);
  const entries = [];
  for (let url = `https://huggingface.co/api/models/${enc(repo)}/tree/${rev}?recursive=true`; url;) {
    const r = await get(url);
    entries.push(...(await r.json()));
    url = /<([^>]+)>;\s*rel="next"/.exec(r.headers.get('link') ?? '')?.[1] ?? null;
  }
  const want = entries.filter((e) => e.type === 'file' && !isIgnored(e.path));
  const files = [];
  const queue = [...want];
  const worker = async () => {
    for (let e = queue.shift(); e; e = queue.shift()) {
      if (e.lfs?.oid && /^[0-9a-f]{64}$/.test(e.lfs.oid)) { files.push({ path: e.path, sha256: e.lfs.oid }); continue; }
      const body = new Uint8Array(await (await get(`https://huggingface.co/${enc(repo)}/resolve/${rev}/${enc(e.path)}`)).arrayBuffer());
      files.push({ path: e.path, sha256: sha256(body) });
    }
  };
  await Promise.all([worker(), worker(), worker(), worker()]);
  return { kind: 'hub', modelName: repo.split('/').pop(), repo, revision: rev, files };
}

async function resolveSubject(att, model, A) {
  const outputs = [att.attest, att.cyclonedx].filter(Boolean);
  if (att['model-dir']) return directorySubject(att['model-dir'], outputs, A.isIgnoredByDefault);
  if (model && existsSync(model) && statSync(model).isFile()) {
    return { kind: 'file', modelName: basename(model), files: [{ path: basename(model), sha256: await hashFile(model) }] };
  }
  if (model && /^[\w.-]+\/[\w.-]+$/.test(model)) return hubSubject(model, A.isIgnoredByDefault);
  throw new Error(`cannot name the subject of ${model ?? 'this run'}: give --model-dir <dir> with the model's files`);
}

/** Judged findings when a policy ran (waivers and overrides applied), the checkers' own otherwise. */
async function findingsOf(pol, run, code) {
  if (pol?.judged) {
    return pol.judged.map((j) => ({ checker: j.checker, rule: j.rule, severity: j.severity, title: j.title, effective: j.effective, gates: j.gates, waived: !!j.waiver, baseline: j.baseline }));
  }
  // No policy ran: the checker's own exit code is the verdict. A finding the
  // policy layer would raise (a peak over the --gpu card) did not stop this
  // run, so it is recorded with its severity and `gates: false`, not as a
  // failure the exit code never reported.
  const { collect } = await import('./policy.mjs');
  return (await collect(run, pol ?? {})).findings.map((f) => ({ checker: f.checker, rule: f.rule, severity: f.severity, title: f.title, gates: code !== 0 && f.severity === 'block' }));
}

/** Write the record(s). Returns the exit code to use: the checker's, or 2 when a record was asked for and could not be written. */
async function write(att, pol, run, code, findings) {
  const A = await lib();
  const subject = await resolveSubject(att, run.model, A);
  const tool = { name: 'neurarch', version: toolVersion(), files: TOOL_FILES.filter((f) => existsSync(join(PKG, f))).map((f) => ({ path: f, sha256: sha256(readFileSync(join(PKG, f))) })) };
  const root = pol?.root ?? process.cwd();
  const inputs = [];
  if (pol?.policyPath && existsSync(pol.policyPath)) inputs.push({ role: 'policy', path: posix(relative(root, pol.policyPath)), sha256: sha256(readFileSync(pol.policyPath)) });
  if (pol?.sourceAbs && existsSync(pol.sourceAbs)) inputs.push({ role: 'source', path: posix(relative(root, pol.sourceAbs)), sha256: sha256(readFileSync(pol.sourceAbs)) });
  const statement = A.buildStatement({
    run, exitCode: code, findings, subject, tool, argv: att.argv ?? [], inputs,
    time: att['attest-time'], url: att['attest-url'], sha256,
  });
  const root8 = statement.predicate[A.EXTENSION_FIELD].subjectSource.rootDigest.sha256.slice(0, 12);
  if (att.attest) {
    writeFileSync(att.attest, A.canonicalJson(statement));
    say(`  attest  ${att.attest} (in-toto ${statement.predicate.result}, ${statement.subject.length} subjects, model root sha256:${root8})`);
  }
  if (att.cyclonedx) {
    const bom = A.buildCycloneDx({ statement, purl: subject.kind === 'hub' ? A.huggingfacePurl(subject.repo, subject.revision) : undefined, time: att['attest-time'] });
    writeFileSync(att.cyclonedx, A.canonicalJson(bom));
    say(`  cyclonedx  ${att.cyclonedx} (CycloneDX ${A.CYCLONEDX_SPEC_VERSION}, machine-learning-model ${subject.repo ?? subject.modelName})`);
  }
}

/** Called by the CLI where it would exit, after the policy layer. */
export async function finish(att, pol, run, code) {
  if (!att?.active) return code;
  try {
    await write(att, pol, run, code, await findingsOf(pol, run, code));
    return code;
  } catch (e) {
    process.stderr.write(`neurarch: no record written: ${e.message}\n`);
    return code === 0 ? 2 : code;
  }
}

/** `neurarch policy apply --attest out.json`: the judged findings from another tool, recorded. */
export async function finishPolicyApply(att, pol, input, ev) {
  if (!att?.active) return;
  if (!ev) { process.stderr.write('neurarch: no record written: policy apply found no .neurarch.yml, so nothing was judged\n'); return 2; }
  const run = { command: 'policy-apply', model: input.model };
  const findings = ev.judged.map((j) => ({ checker: j.checker, rule: j.rule, severity: j.severity, title: j.title, effective: j.effective, gates: j.gates, waived: !!j.waiver, baseline: j.baseline }));
  try { await write(att, pol, run, ev.exitCode, findings); } catch (e) {
    process.stderr.write(`neurarch: no record written: ${e.message}\n`);
    return 2;
  }
}
