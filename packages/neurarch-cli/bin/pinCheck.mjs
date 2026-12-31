/**
 * `neurarch pin-check [paths...]`: Hugging Face downloads not pinned to a
 * commit, in .py, .ipynb, YAML, shell scripts and Dockerfiles. Aligned with
 * Bandit B615. The scanning is src/utils/policy/pinCheck.ts (through
 * policy.bundle.mjs); this file walks the tree, optionally asks the Hub for
 * the current commit (`--resolve`, off by default: no network unless asked),
 * prints, and hands the findings to the policy layer for `.neurarch.yml`
 * severities, waivers, the baseline and `--sarif`.
 */
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { join, relative, resolve, sep } from 'node:path';

const SKIP_DIRS = new Set(['.git', '.hg', '.svn', 'node_modules', '.venv', 'venv', 'env', '__pycache__', '.tox', '.nox', '.mypy_cache', '.pytest_cache', '.ruff_cache', 'site-packages', '.ipynb_checkpoints']);
const MAX_BYTES = 5 * 1024 * 1024;

const tty = process.stdout.isTTY && !process.env.NO_COLOR;
const c = (code, s) => (tty ? `\x1b[${code}m${s}\x1b[0m` : String(s));
const posix = (p) => p.split(sep).join('/');

function* walk(abs, kindOf) {
  let st;
  try { st = statSync(abs); } catch { return; }
  if (st.isFile()) { if (kindOf(abs) && st.size <= MAX_BYTES) yield abs; return; }
  if (!st.isDirectory()) return;
  let entries;
  try { entries = readdirSync(abs, { withFileTypes: true }); } catch { return; }
  for (const e of entries.sort((a, b) => a.name.localeCompare(b.name))) {
    if (e.isDirectory() && SKIP_DIRS.has(e.name)) continue;
    if (e.isSymbolicLink()) continue;
    yield* walk(join(abs, e.name), kindOf);
  }
}

/** The commit `main` points at now, or null. Only called with --resolve. */
async function headSha(repoType, id) {
  const url = `https://huggingface.co/api/${repoType === 'dataset' ? 'datasets' : 'models'}/${id}/revision/main`;
  const headers = process.env.HF_TOKEN ? { Authorization: `Bearer ${process.env.HF_TOKEN}` } : {};
  try {
    const r = await fetch(url, { headers, signal: AbortSignal.timeout(10_000) });
    if (!r.ok) return null;
    const j = await r.json();
    return typeof j.sha === 'string' && /^[0-9a-f]{40}$/.test(j.sha) ? j.sha : null;
  } catch { return null; }
}

const HELP = `neurarch pin-check: Hugging Face downloads that are not pinned to a commit

  npx neurarch pin-check [paths...] [--resolve] [--strict] [--json] [--sarif out.sarif] [--policy .neurarch.yml]

Reads .py, .ipynb, YAML, shell scripts and Dockerfiles (default: the current
directory) for from_pretrained / load_dataset / hf_hub_download /
snapshot_download / pipeline(model=...), vllm serve, the vLLM and SGLang server
modules, huggingface-cli / hf download, and YAML model keys (base_model,
model_name_or_path, ...) with no revision, or with a branch or tag as the
revision. Aligned with Bandit B615; # nosec and # nosec B615 are honoured.

  pin/hf-unpinned            NX-PIN-001  warn  a repo id and no revision
  pin/hf-floating-revision   NX-PIN-002  warn  revision is main, a tag or a PR ref
  pin/hf-unpinned-dynamic    NX-PIN-003  info  the repo id is a variable and there is no revision

--resolve asks the Hub API for the commit main points at now and puts that sha
in the fix (network; HF_TOKEN is sent for gated repos). Off by default.

--strict exits 1 on any warn, with no policy file: for a pre-commit hook or a
CI step. Info findings (a repo id held in a variable) never fail it.

Severity per rule in .neurarch.yml, e.g.  rules: { pin/hf-unpinned: block }
Once pinned, extend https://www.neurarch.com/changes-feeds/renovate/preset.json
in renovate.json and Renovate opens a PR when a tracked model moves.
`;

export async function pinCheckCommand(args, pol, policyFinish) {
  const L = await import('../policy.bundle.mjs');
  const o = { paths: [] };
  for (const a of args) {
    if (a === '-h' || a === '--help') { process.stdout.write(HELP); return 0; }
    if (a === '--json') o.json = true;
    else if (a === '--resolve') o.resolve = true;
    else if (a === '--strict') o.strict = true;
    else if (a.startsWith('-')) { process.stderr.write(`neurarch pin-check: unknown flag ${a} (--help)\n`); return 2; }
    else o.paths.push(a);
  }
  if (!o.paths.length) o.paths.push('.');
  const root = pol?.root ?? process.cwd();
  const kindOf = (p) => L.pinFileKind(posix(p));

  const hits = [];
  const sources = [];
  let files = 0;
  for (const p of o.paths) {
    const abs = resolve(p);
    try { statSync(abs); } catch { process.stderr.write(`neurarch pin-check: ${p}: no such file or directory\n`); return 2; }
    for (const f of walk(abs, kindOf)) {
      let text;
      try { text = readFileSync(f, 'utf8'); } catch { continue; }
      files++;
      const rel = posix(relative(root, f)) || posix(f);
      const found = L.scanPins(rel, text);
      hits.push(...found);
      sources.push({ path: rel, text });
    }
  }

  const shas = {};
  let resolvedOn;
  if (o.resolve) {
    resolvedOn = new Date().toISOString().slice(0, 10);
    const ids = [...new Set(hits.filter((h) => h.repo).map((h) => `${h.repoType}:${h.repo}`))];
    await Promise.all(ids.map(async (k) => {
      const [type, ...rest] = k.split(':');
      const sha = await headSha(type, rest.join(':'));
      if (sha) shas[k] = sha;
    }));
  }
  const findings = L.fromPinCheck(hits, { shas, resolvedOn });
  const code = findings.some((f) => f.severity === 'block' || (o.strict && f.severity === 'warn')) ? 1 : 0;

  const out = o.json ? process.stderr : process.stdout;
  if (o.json) {
    process.stdout.write(JSON.stringify({ files, hits, findings, resolved: o.resolve ? shas : undefined }, null, 2) + '\n');
  } else {
    const counted = findings.filter((f) => f.severity !== 'info').length;
    out.write(`\n  ${c('1', 'pin-check')}  ${files} file${files === 1 ? '' : 's'} read, ${counted} download${counted === 1 ? '' : 's'} not pinned to a commit${findings.length > counted ? `, ${findings.length - counted} with the repo id in a variable` : ''}\n\n`);
    for (const f of findings) {
      const lvl = f.severity === 'info' ? c('2', 'info') : c('33', 'warn');
      out.write(`  ${lvl}  ${f.path}:${f.line}  ${f.title}  ${c('2', `[${f.rule}]`)}\n`);
      out.write(`        ${c('2', `fix: ${f.fix.split(' Then extend ')[0]}`)}\n`);
    }
    if (hits.some((h) => h.repoType === 'model' && h.rule !== 'pin/hf-unpinned-dynamic')) {
      out.write(`\n  Once pinned, extend ${L.RENOVATE_PRESET_URL} in renovate.json:\n  Renovate opens one PR per model when a tracked model's main moves, linking what changed (${L.CHANGE_FEEDS_URL}).\n`);
    }
    if (!findings.length) out.write(`  every Hugging Face download found is pinned to a commit (or none was found)\n`);
    if (o.resolve) {
      const want = new Set(hits.filter((h) => h.repo).map((h) => `${h.repoType}:${h.repo}`)).size;
      out.write(`\n  ${c('2', `--resolve: read ${Object.keys(shas).length} of ${want} current commits from the Hub on ${resolvedOn}`)}\n`);
    }
    out.write('\n');
  }

  const scopes = sources.map((s) => ({ checker: 'pin', path: s.path }));
  return policyFinish(pol, { command: 'pin-check', json: o.json, findings, sources, scopes }, code);
}
