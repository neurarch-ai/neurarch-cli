/**
 * --modelaudit for `neurarch scan` and `neurarch gate`: runs ModelAudit
 * (github.com/promptfoo/modelaudit) as a child process over model files that
 * are already on this machine, and folds what it reports into the security
 * lane. The reading is src/utils/policy/modelAudit.ts.
 *
 * Which files: weights, archives and chat templates under the scanned paths,
 * and for each Hub model pinned to a commit, that commit's snapshot in the
 * local Hugging Face cache. Nothing is downloaded. A pinned model whose files
 * are not in the cache, and a model with no pin, are "not checked".
 *
 * The child gets our environment minus every OPENAI_* variable (ModelAudit's
 * AI triage sends findings and document text to OpenAI when OPENAI_API_KEY is
 * set), with --no-triage, and with ModelAudit's telemetry turned off.
 */
import { spawn } from 'node:child_process';
import { accessSync, constants, existsSync, readFileSync, readdirSync, realpathSync, statSync } from 'node:fs';
import { homedir } from 'node:os';
import { delimiter, join, relative, sep } from 'node:path';

const posix = (p) => p.split(sep).join('/');
const SKIP_DIRS = new Set(['.git', '.hg', '.svn', 'node_modules', '.venv', 'venv', 'env', '__pycache__', '.tox', '.nox', 'site-packages', '.ipynb_checkpoints']);
const MAX_LOCAL = 500;

/** The `modelaudit` executable on PATH, or null. */
export function findModelAudit(env = process.env) {
  const names = process.platform === 'win32' ? ['modelaudit.exe', 'modelaudit.cmd', 'modelaudit'] : ['modelaudit'];
  for (const dir of (env.PATH ?? '').split(delimiter)) {
    if (!dir) continue;
    for (const n of names) {
      const p = join(dir, n);
      try { if (statSync(p).isFile()) { accessSync(p, constants.X_OK); return p; } } catch { /* next */ }
    }
  }
  return null;
}

function* artifacts(abs, re) {
  let st;
  try { st = statSync(abs); } catch { return; }
  if (st.isFile()) { if (re.test(posix(abs))) yield abs; return; }
  if (!st.isDirectory()) return;
  let entries;
  try { entries = readdirSync(abs, { withFileTypes: true }); } catch { return; }
  for (const e of entries.sort((a, b) => a.name.localeCompare(b.name))) {
    if (e.isDirectory() && SKIP_DIRS.has(e.name)) continue;
    if (e.isSymbolicLink()) continue;
    yield* artifacts(join(abs, e.name), re);
  }
}

function* snapshotFiles(dir, base = dir) {
  let entries;
  try { entries = readdirSync(dir, { withFileTypes: true }); } catch { return; }
  for (const e of entries.sort((a, b) => a.name.localeCompare(b.name))) {
    const p = join(dir, e.name);
    let st;
    try { st = statSync(p); } catch { continue; } // a dangling link: a blob that was never fetched
    if (st.isDirectory()) yield* snapshotFiles(p, base);
    else if (st.isFile()) yield { real: realpathSync(p), name: posix(relative(base, p)) };
  }
}

/** The snapshot folder of `id` at `pin` in the local cache, or null. A short commit matches one snapshot; a branch or tag goes through refs/. */
function snapshotAt(cache, id, pin, L) {
  const repo = join(cache, L.hubRepoFolder(id));
  const snaps = join(repo, 'snapshots');
  if (!existsSync(snaps)) return null;
  let sha = null;
  if (/^[0-9a-f]{7,40}$/i.test(pin)) {
    const hits = readdirSync(snaps).filter((n) => n.toLowerCase().startsWith(pin.toLowerCase()));
    if (hits.length === 1) sha = hits[0];
  }
  if (!sha) { try { sha = readFileSync(join(repo, 'refs', pin), 'utf8').trim(); } catch { /* not a ref */ } }
  return sha && existsSync(join(snaps, sha)) ? { dir: join(snaps, sha), sha } : null;
}

/**
 * What to hand ModelAudit: targets plus a "not checked" line for every model it cannot be given.
 * `models` are scan results ({ id, pinned, oci }).
 */
export function collectTargets(models, paths, root, L, env = process.env) {
  const targets = [];
  const notChecked = [];
  const local = [];
  for (const p of paths) for (const f of artifacts(p, L.MODEL_ARTIFACT)) local.push(f);
  for (const f of local.slice(0, MAX_LOCAL)) targets.push({ path: f, file: posix(relative(root, f)) || posix(f) });
  if (local.length > MAX_LOCAL) notChecked.push(`ModelAudit on ${local.length - MAX_LOCAL} more model file${local.length - MAX_LOCAL === 1 ? '' : 's'} under the scanned paths: the first ${MAX_LOCAL} were given to it.`);
  const cache = L.hubCacheDir(env, homedir());
  const seen = new Set();
  for (const m of models) {
    if (m.oci || seen.has(`${m.id}@${m.pinned ?? ''}`)) continue;
    seen.add(`${m.id}@${m.pinned ?? ''}`);
    if (!m.pinned) { notChecked.push(`ModelAudit on ${m.id}: not pinned to a commit, so there is no fixed set of files to scan.`); continue; }
    const snap = snapshotAt(cache, m.id, m.pinned, L);
    const files = snap ? [...snapshotFiles(snap.dir)] : [];
    if (!files.length) { notChecked.push(`ModelAudit on ${m.id} @ ${m.pinned.slice(0, 12)}: the files at that commit are not in the local Hugging Face cache (${cache}), and neurarch downloads no weights. \`hf download ${m.id} --revision ${m.pinned}\` puts them there.`); continue; }
    for (const f of files) targets.push({ path: f.real, file: f.name, model: m.id, at: snap.sha });
  }
  return { targets, notChecked };
}

function exec(bin, args, env, timeoutMs) {
  return new Promise((done) => {
    let out = '', err = '', timedOut = false, child;
    try { child = spawn(bin, args, { env, stdio: ['ignore', 'pipe', 'pipe'] }); } catch (e) { done({ code: null, out, err: String(e), timedOut }); return; }
    const timer = setTimeout(() => { timedOut = true; child.kill('SIGKILL'); }, timeoutMs);
    child.stdout.on('data', (b) => { if (out.length < 256 * 1024 * 1024) out += b; });
    child.stderr.on('data', (b) => { err = (err + b).slice(-8000); });
    let finished = false;
    const finish = (code) => { if (finished) return; finished = true; clearTimeout(timer); done({ code: timedOut ? null : code, out, err, timedOut }); };
    child.on('error', (e) => { err += String(e); finish(null); });
    child.on('close', (code) => finish(typeof code === 'number' ? code : null));
  });
}

const firstLine = (s) => (s || '').split('\n').map((x) => x.trim()).filter(Boolean).slice(-2).join(' ').slice(0, 200);

/**
 * The whole pass. Returns what scan prints and writes under `modelaudit`:
 * { ran, version, reason?, files, findings, notChecked }. Never throws.
 */
export async function modelAuditPass(models, paths, root, L, { timeoutSeconds = 600, env = process.env } = {}) {
  const bin = findModelAudit(env);
  if (!bin) return { ran: false, version: null, reason: 'not installed', files: 0, findings: [], notChecked: ['ModelAudit: not run, because `modelaudit` is not on PATH (pip install modelaudit). Nothing it checks was checked.'] };
  const { targets, notChecked } = collectTargets(models, paths, root, L, env);
  if (!targets.length) return { ran: false, version: null, reason: 'no model files on this machine', files: 0, findings: [], notChecked: notChecked.length ? notChecked : ['ModelAudit: not run, because no model file was found under the scanned paths or in the local cache.'] };
  const childEnv = L.modelAuditEnv(env);
  const v = await exec(bin, ['--version'], childEnv, 15_000);
  const version = /(\d+\.\d+(?:\.\d+)?\S*)/.exec(v.out || v.err)?.[1] ?? null;
  let r = await exec(bin, L.modelAuditArgs(targets.map((t) => t.path), { timeoutSeconds }), childEnv, Math.round(timeoutSeconds * 1100) + 2000);
  // A release from before --no-triage: run again without it. The key is already gone from the environment.
  if (r.code === 2 && /no such option/i.test(r.err) && /--no-triage/.test(r.err)) r = await exec(bin, L.modelAuditArgs(targets.map((t) => t.path), { timeoutSeconds, triageFlag: false }), childEnv, Math.round(timeoutSeconds * 1100) + 2000);
  const base = { version, files: targets.length };
  if (r.timedOut) return { ran: false, ...base, reason: 'timed out', findings: [], notChecked: [...notChecked, `ModelAudit: did not finish within ${timeoutSeconds} s over ${targets.length} file${targets.length === 1 ? '' : 's'}; nothing it checks was checked.`] };
  const report = L.parseModelAuditJson(r.out);
  if (!report) return { ran: false, ...base, reason: 'no report', findings: [], notChecked: [...notChecked, `ModelAudit: exited ${r.code ?? 'without a code'} with no JSON report (${firstLine(r.err) || 'no output'}); nothing it checks was checked.`] };
  const read = L.readModelAuditReport(report, targets);
  return { ran: true, ...base, exit: r.code, filesScanned: read.filesScanned, findings: read.findings, notChecked: [...notChecked, ...read.notChecked] };
}
