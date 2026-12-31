/**
 * The repo's policy around every pre-check: `.neurarch.yml`, waivers,
 * baselines and SARIF. This file is the CLI's glue (files, git, network,
 * clock); every decision is in src/utils/policy/ through policy.bundle.mjs.
 *
 * Nothing here runs unless it has something to do: with no policy file in the
 * repo, no baseline, and no --sarif / --policy / baseline flag, `finish`
 * returns the checker's own exit code and prints nothing, so the CLI behaves
 * exactly as it did before this file existed.
 *
 *   neurarch layout <id> ... [--policy .neurarch.yml] [--no-policy] [--sarif out.sarif]
 *       [--source launch.sh] [--changed-lines changes.diff | "path:3-5,9"] [--cluster prod]
 *       [--baseline .neurarch/baseline.json] [--all]
 *   neurarch baseline layout <id> ...        write what this run finds as the baseline
 *   neurarch policy show | validate | schema | apply
 */
import { existsSync, readFileSync, writeFileSync, mkdirSync, statSync } from 'node:fs';
import { dirname, join, relative, resolve, sep } from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const POLICY_NAMES = ['.neurarch.yml', '.neurarch.yaml'];
const VALUED = ['--policy', '--sarif', '--source', '--changed-lines', '--cluster', '--baseline'];
const BARE = ['--no-policy', '--all'];

let bundle;
const lib = async () => (bundle ??= await import('../policy.bundle.mjs'));
const toolVersion = () => { try { return JSON.parse(readFileSync(join(HERE, '..', 'package.json'), 'utf8')).version; } catch { return '0.0.0'; } };

const posix = (p) => p.split(sep).join('/');

function repoRoot(from) {
  let d = resolve(from);
  for (;;) {
    if (existsSync(join(d, '.git'))) return d;
    const up = dirname(d);
    if (up === d) return null;
    d = up;
  }
}

/** The nearest `.neurarch.yml` from `from` up to the repo root (or the filesystem root). */
export function discoverPolicy(from = process.cwd()) {
  const stop = repoRoot(from);
  let d = resolve(from);
  for (;;) {
    for (const n of POLICY_NAMES) if (existsSync(join(d, n))) return join(d, n);
    if (d === stop) return null;
    const up = dirname(d);
    if (up === d) return null;
    d = up;
  }
}

/** Pull the policy flags out of argv (in place) and say what this run will do. */
function takeFlags(args) {
  const o = {};
  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === '--') break; // serve-check: everything after is the launch command
    const eq = /^(--[a-z-]+)=(.*)$/.exec(a);
    if (eq && VALUED.includes(eq[1])) { o[eq[1].slice(2)] = eq[2]; args.splice(i--, 1); continue; }
    if (VALUED.includes(a)) { o[a.slice(2)] = args[i + 1]; args.splice(i--, 2); continue; }
    if (BARE.includes(a)) { o[a.slice(2)] = true; args.splice(i--, 1); }
  }
  return o;
}

function gitBlameDate(root, file, line) {
  if (!root || !file || !line) return null;
  try {
    const out = execFileSync('git', ['blame', '--porcelain', '-L', `${line},${line}`, '--', file], { cwd: root, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'], timeout: 5000 });
    if (/^0{40}\b/.test(out)) return null; // not committed yet
    const t = /^author-time (\d+)$/m.exec(out);
    return t ? new Date(Number(t[1]) * 1000).toISOString().slice(0, 10) : null;
  } catch { return null; }
}

function presetSource(root) {
  return {
    async readLocal(p) { return readFileSync(resolve(root, p), 'utf8'); },
    async fetchGithub({ org, repo, path, tag }) {
      const url = `https://raw.githubusercontent.com/${org}/${repo}/${tag ?? 'HEAD'}/${path}`;
      const headers = process.env.GITHUB_TOKEN ? { Authorization: `Bearer ${process.env.GITHUB_TOKEN}` } : {};
      const r = await fetch(url, { headers, signal: AbortSignal.timeout(10_000) });
      if (!r.ok) throw new Error(`${url} answered ${r.status}`);
      return r.text();
    },
  };
}

function waiverDeps(root, now = () => new Date()) {
  const storePath = root ? join(root, '.neurarch', 'waivers-seen.json') : null;
  let store = {};
  try { if (storePath && existsSync(storePath)) store = JSON.parse(readFileSync(storePath, 'utf8')); } catch { store = {}; }
  return {
    now,
    createdFromBlame: (w) => (w.origin.kind === 'preset' && !w.origin.file ? null : gitBlameDate(root, w.origin.file, w.origin.line)),
    firstSeen: (k) => store[k] ?? null,
    recordFirstSeen: (k, d) => {
      if (!storePath) return;
      store[k] = d;
      try { mkdirSync(dirname(storePath), { recursive: true }); writeFileSync(storePath, JSON.stringify(store, null, 2) + '\n'); } catch { /* read-only checkout: the date is still today, and the finding says so */ }
    },
  };
}

/** Read and resolve a policy file. Exits 2 when it cannot be read: a half-read policy is one nobody wrote. */
async function loadAt(path, root) {
  const L = await lib();
  const rel = posix(relative(root, path));
  const r = await L.loadPolicy(readFileSync(path, 'utf8'), rel, presetSource(root));
  if (r.errors.length) {
    process.stderr.write(`neurarch: cannot use ${rel}:\n${r.errors.map((e) => `  ${e}`).join('\n')}\n`);
    process.exit(2);
  }
  return r;
}

/**
 * The `defaults:` of the policy this run would use, for a command that does not go through `setup`
 * (scan, and the gate's own switches). A policy that cannot be read gives none: the commands that
 * enforce it say why; this only fills a default.
 */
export async function policyDefaults(from = process.cwd()) {
  try {
    const root = repoRoot(from) ?? from;
    const path = process.env.NEURARCH_POLICY ? resolve(process.env.NEURARCH_POLICY) : discoverPolicy(from);
    if (!path || !existsSync(path)) return {};
    const L = await lib();
    const r = await L.loadPolicy(readFileSync(path, 'utf8'), posix(relative(root, path)), presetSource(root));
    return r.errors.length ? {} : r.policy?.defaults ?? {};
  } catch { return {}; }
}

const say = (s) => process.stderr.write((process.stderr.isTTY && !process.env.NO_COLOR ? `\x1b[2m${s}\x1b[0m` : s) + '\n');

/**
 * Called first thing by the CLI with its argv. Removes the policy flags,
 * handles the `baseline` prefix, fills command flags from `defaults:` that the
 * command did not give, and returns the state `finish` needs.
 */
export async function setup(args) {
  const st = { baselineMode: false };
  if (args[0] === 'baseline') { args.shift(); st.baselineMode = true; }
  Object.assign(st, takeFlags(args));
  st.root = repoRoot(process.cwd()) ?? process.cwd();
  st.policyPath = st['no-policy'] ? null : st.policy ? resolve(st.policy) : process.env.NEURARCH_POLICY ? resolve(process.env.NEURARCH_POLICY) : discoverPolicy();
  if (st.policy && !existsSync(st.policyPath)) { process.stderr.write(`neurarch: --policy ${st.policy}: no such file\n`); process.exit(2); }
  st.baselinePath = st.baseline ? resolve(st.baseline) : join(st.root, '.neurarch', 'baseline.json');
  st.active = !!(st.policyPath || st.sarif || st.baselineMode || existsSync(st.baselinePath));
  if (!st.active) return st;

  if (st.policyPath) {
    st.loaded = await loadAt(st.policyPath, st.root);
    const d = st.loaded.policy.defaults;
    const cmd = args[0];
    const has = (f) => args.some((a, i) => (a === f || a.startsWith(`${f}=`)) && (args.indexOf('--') < 0 || i < args.indexOf('--')));
    const inject = (flag, value) => {
      const dd = args.indexOf('--');
      if (dd >= 0) args.splice(dd, 0, flag, String(value)); else args.push(flag, String(value));
      say(`  policy default: ${flag} ${value} (from ${posix(relative(st.root, st.policyPath))})`);
    };
    const sized = has('--batch') || has('--data') || has('--inference');
    if (d.gpu && !has('--gpu') && !['oom', 'rightsize', 'policy', 'pin-check', 'template-check', 'scan', 'weights-diff'].includes(cmd)) inject('--gpu', d.gpu);
    if (d.seq_len && !has('--seq-len') && (cmd === 'layout' || (!['serve-check', 'oom', 'rightsize', 'policy', 'pin-check'].includes(cmd) && sized))) inject('--seq-len', d.seq_len);
  }
  if (st.source) {
    st.sourceAbs = resolve(st.source);
    try { st.sourceText = readFileSync(st.sourceAbs, 'utf8'); } catch (e) { process.stderr.write(`neurarch: --source ${st.source}: ${e.message}\n`); process.exit(2); }
    st.sourceRel = posix(relative(st.root, st.sourceAbs));
  }
  st.cluster = st.cluster ?? process.env.NEURARCH_CLUSTER ?? process.env.SLURM_CLUSTER_NAME;
  return st;
}

/** Checker output -> findings + budget facts, through the bundle's thin adapters. */
export async function collect(run, st) {
  const L = await lib();
  const ctx = { model: run.model, path: st.sourceRel };
  const findings = [];
  const facts = { model: run.model };
  if (run.layout) findings.push(...L.fromLayout(run.layout, ctx));
  if (run.serve) { findings.push(...L.fromServe(run.serve, ctx)); if (run.engine) facts.engine = run.engine; }
  if (run.lint) findings.push(...L.fromLint(run.lint, ctx));
  if (run.dataFit) findings.push(...L.fromDataFit(run.dataFit, ctx));
  if (run.change) findings.push(...L.fromChangeGate(run.change.gate, ctx));
  if (run.findings) findings.push(...run.findings); // pin-check: already findings, each with its own file and line
  const policy = st.loaded?.policy;
  if (run.cost || run.inference) {
    const { PREFLIGHT_GPUS } = await import('../engine.bundle.mjs');
    const cards = PREFLIGHT_GPUS.map((g) => ({ name: g.name, gb: g.gb, id: g.hwId }));
    const mopts = { gpu: run.gpu, fleet: policy?.defaults.cards, headroom: policy?.defaults.headroom, cards };
    if (run.cost) findings.push(...L.memoryFindings({ kind: 'training', peakGb: run.cost.peakGb, upperGb: run.cost.peakGbUpper }, mopts, ctx));
    if (run.inference) findings.push(...L.memoryFindings({ kind: 'inference', peakGb: run.inference.peakGb }, mopts, ctx));
    if (run.cost?.estCostUsd != null && run.dataGiven) facts.estCostUsd = run.cost.estCostUsd;
  }
  if (run.params != null) facts.params = run.params;
  if (run.gpu) facts.cards = [run.gpu];
  return { findings, facts: [facts] };
}

/**
 * Called by the CLI where it would exit. `code` is the checker's own exit
 * code; the return value is the one to exit with.
 */
export async function finish(st, run, code) {
  if (!st?.active) return code;
  const L = await lib();
  const { findings, facts } = await collect(run, st);
  const policy = st.loaded?.policy;
  const ctx = { model: run.model, path: st.sourceRel, cluster: st.cluster };

  const policyFindings = [...(st.loaded?.findings ?? [])];
  let inline = [];
  const inlineFrom = [...(st.sourceText != null ? [{ path: st.sourceRel, text: st.sourceText }] : []), ...(run.sources ?? [])];
  for (const src of inlineFrom) {
    const p = L.parseInlineWaivers(src.text, src.path);
    inline.push(...p.waivers);
    for (const pr of p.problems) policyFindings.push({ checker: 'policy', rule: 'policy/inline-waiver-unreadable', severity: 'warn', title: pr.message, path: src.path, line: pr.line });
  }

  let baseline;
  if (!st.baselineMode && existsSync(st.baselinePath)) {
    const b = L.readBaseline(readFileSync(st.baselinePath, 'utf8'));
    if (b.error) { process.stderr.write(`neurarch: ${posix(relative(st.root, st.baselinePath))}: ${b.error}\n`); return 2; }
    baseline = b.baseline;
  }

  const ev = L.evaluate({ policy, findings, facts, inline, policyFindings, baseline, ctx }, waiverDeps(st.root));
  st.judged = ev.judged; // --attest records what the policy concluded, not only what the checkers said
  const out = run.json ? process.stderr : process.stdout;
  const policyRel = st.policyPath ? posix(relative(st.root, st.policyPath)) : undefined;
  const baselineRel = posix(relative(st.root, st.baselinePath));

  if (st.baselineMode) {
    const prev = existsSync(st.baselinePath) ? L.readBaseline(readFileSync(st.baselinePath, 'utf8')).baseline : undefined;
    const checkerFindings = ev.judged.filter((j) => j.checker !== 'policy');
    const scopes = run.scopes ?? [...new Set(['layout', 'serve', 'lint', 'data-fit', 'change', 'memory', 'budget'])].map((checker) => ({ checker, model: run.model, path: st.sourceRel }));
    const next = L.mergeBaseline(prev, checkerFindings, scopes, L.today(new Date()));
    mkdirSync(dirname(st.baselinePath), { recursive: true });
    writeFileSync(st.baselinePath, JSON.stringify(next, null, 2) + '\n');
    out.write(`\n  baseline  ${checkerFindings.length} finding${checkerFindings.length === 1 ? '' : 's'} from this run written to ${baselineRel} (${next.findings.length} in the file). Later runs fail only on new ones; --all shows every one.\n\n`);
    return 0;
  }

  if (st.sarif) {
    const sarif = L.buildSarif({
      command: run.command, model: run.model, source: st.sourceRel, policyFile: policyRel, judged: ev.judged,
      changed: st['changed-lines'] ? L.parseChangedLines(existsSync(st['changed-lines']) && statSync(st['changed-lines']).isFile() ? readFileSync(st['changed-lines'], 'utf8') : st['changed-lines']) : undefined,
      includeExisting: !!st.all, toolVersion: toolVersion(),
      readText: (p) => { try { return readFileSync(resolve(st.root, p), 'utf8'); } catch { return undefined; } },
    });
    writeFileSync(st.sarif, JSON.stringify(sarif, null, 2) + '\n');
  }
  out.write('\n' + L.renderPolicyText(ev, { policyFile: policyRel, presets: policy?.presets, baselineFile: baseline ? baselineRel : undefined, showAll: !!st.all }));
  if (st.sarif) out.write(`  sarif   ${st.sarif} (${((n) => `${n} result${n === 1 ? '' : 's'}`)(ev.judged.filter((j) => j.effective !== 'off' && (st.all || j.baseline !== 'existing')).length)})\n`);
  out.write('\n');
  return ev.exitCode;
}

/** `neurarch policy <show | validate | schema | apply>`. */
export async function policyCommand(args, hooks = {}) {
  const sub = args[0];
  const L = await lib();
  const json = args.includes('--json');
  const st = { root: repoRoot(process.cwd()) ?? process.cwd() };
  const pIdx = args.indexOf('--policy');
  const explicit = pIdx >= 0 ? args[pIdx + 1] : args.find((a, i) => i > 0 && !a.startsWith('--') && args[i - 1] !== '--policy' && args[i - 1] !== '--cluster');
  const path = explicit ? resolve(explicit) : process.env.NEURARCH_POLICY ? resolve(process.env.NEURARCH_POLICY) : discoverPolicy();

  if (sub === 'schema') { process.stdout.write(JSON.stringify(L.POLICY_SCHEMA, null, 2) + '\n'); return 0; }
  if (!sub || sub === '-h' || sub === '--help') {
    process.stdout.write(`neurarch policy: the repo's .neurarch.yml

  npx neurarch policy show [--policy .neurarch.yml] [--json]   the effective policy after presets, and every waiver's dates
  npx neurarch policy validate [file]                          exit 0 when the file can be used, 2 with the reasons when not
  npx neurarch policy schema                                   the JSON Schema (also at https://neurarch.com/schema/neurarch-policy-v1.json)
  npx neurarch policy apply --json [--policy p] [--cluster c] < findings.json
                                     judge findings from another tool (the SkyPilot and SLURM helpers use this)

Every check also takes: --policy <file> | --no-policy, --sarif <out.sarif>, --source <launch file>,
--changed-lines <diff | path:lines>, --cluster <name>, --baseline <file>, --all.
\`npx neurarch baseline <check ...>\` writes what that check finds to .neurarch/baseline.json.
`);
    return 0;
  }
  if (sub === 'apply') {
    let input;
    try { input = JSON.parse(await new Promise((res, rej) => { let s = ''; process.stdin.setEncoding('utf8'); process.stdin.on('data', (d) => { s += d; }); process.stdin.on('end', () => res(s)); process.stdin.on('error', rej); })); } catch (e) {
      process.stdout.write(JSON.stringify({ error: `stdin is not JSON: ${e.message}` }) + '\n'); return 2;
    }
    if (!path || !existsSync(path)) { process.stdout.write(JSON.stringify({ policy: null, findings: [], exitCode: 0 }) + '\n'); return (await hooks.onApply?.(input, null, { root: st.root })) ?? 0; }
    const rel = posix(relative(st.root, path));
    const r = await L.loadPolicy(readFileSync(path, 'utf8'), rel, presetSource(st.root));
    if (r.errors.length) { process.stdout.write(JSON.stringify({ policy: rel, error: r.errors.join('; ') }) + '\n'); return 2; }
    const cIdx = args.indexOf('--cluster');
    const ctx = { model: input.model, path: input.path, cluster: cIdx >= 0 ? args[cIdx + 1] : input.cluster };
    const ev = L.evaluate({ policy: r.policy, findings: input.findings ?? [], facts: input.facts ?? [], policyFindings: r.findings, ctx }, waiverDeps(st.root));
    process.stdout.write(JSON.stringify({ policy: rel, presets: r.policy.presets, budget: r.policy.budget, findings: ev.judged, counts: ev.counts, exitCode: ev.exitCode }) + '\n');
    return (await hooks.onApply?.(input, ev, { root: st.root, policyPath: path })) ?? 0;
  }
  if (!path || !existsSync(path)) { process.stderr.write(`neurarch policy ${sub}: no .neurarch.yml here or above (give --policy <file>)\n`); return 2; }
  const rel = posix(relative(st.root, path));
  const r = await L.loadPolicy(readFileSync(path, 'utf8'), rel, presetSource(st.root));
  if (r.errors.length) {
    if (json) process.stdout.write(JSON.stringify({ policy: rel, ok: false, errors: r.errors }, null, 2) + '\n');
    else process.stderr.write(`${rel}: cannot be used\n${r.errors.map((e) => `  ${e}`).join('\n')}\n`);
    return 2;
  }
  if (sub === 'validate') {
    if (json) process.stdout.write(JSON.stringify({ policy: rel, ok: true, presets: r.policy.presets, findings: r.findings }, null, 2) + '\n');
    else process.stdout.write(`${rel}: ok${r.policy.presets.length ? ` (extends ${r.policy.presets.join(', ')})` : ''}, ${Object.keys(r.policy.rules).length} rule override(s), ${r.policy.waivers.length} waiver(s)\n${r.findings.map((f) => `  ${f.severity} ${f.rule}: ${f.title}\n`).join('')}`);
    return 0;
  }
  if (sub === 'show') {
    const { waivers, findings } = L.resolveWaivers(r.policy.waivers, waiverDeps(st.root));
    if (json) { process.stdout.write(JSON.stringify({ policy: r.policy, waivers, findings: [...r.findings, ...findings] }, null, 2) + '\n'); return 0; }
    const p = r.policy;
    const lines = [`${rel}${p.presets.length ? `  extends ${p.presets.join(', ')}` : ''}`];
    if (Object.keys(p.defaults).length) lines.push(`  defaults  ${Object.entries(p.defaults).map(([k, v]) => `${k}=${Array.isArray(v) ? v.join(',') : v}`).join('  ')}`);
    if (Object.keys(p.budget).length) lines.push(`  budget    ${Object.entries(p.budget).map(([k, v]) => `${k}=${Array.isArray(v) ? v.join(',') : v}`).join('  ')}`);
    if (p.engines.length) lines.push(`  engines   ${p.engines.join(', ')}`);
    for (const [k, v] of Object.entries(p.rules)) lines.push(`  rule      ${k}: ${v}`);
    for (const w of waivers) {
      const state = w.invalid ? `does not apply (${w.invalid})` : w.expired ? `EXPIRED ${w.expires}` : `in force until ${w.expires}${w.expiresSource === 'defaulted' ? ' (defaulted: created + 30 days)' : ''}`;
      lines.push(`  waiver    ${w.rule}${w.model ? ` model=${w.model}` : ''}${w.path ? ` path=${w.path}` : ''}${w.cluster ? ` cluster=${w.cluster}` : ''}  owner=${w.owner ?? '-'}  created ${w.created} (${w.createdSource})  ${state}`);
    }
    for (const f of [...r.findings, ...findings]) lines.push(`  ${f.severity.padEnd(5)}     ${f.rule}: ${f.title}`);
    process.stdout.write(lines.join('\n') + '\n');
    return 0;
  }
  process.stderr.write(`neurarch policy: unknown subcommand ${sub} (show, validate, schema, apply)\n`);
  return 2;
}
