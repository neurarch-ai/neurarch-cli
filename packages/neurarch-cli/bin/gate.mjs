/**
 * neurarch gate: one decision before a change goes live.
 *
 * Runs the three checks the CLI already has, over one repository, and adds
 * them up:
 *
 *   1. the exact weights and code    `scan` on the paths
 *   2. a model that fits the GPU     `serve-check` on every launch line the
 *                                     scanned files contain, on the card given
 *                                     (or the one a SkyPilot task names)
 *   3. a prompt that renders the same `template-check` on every model a launch serves
 *
 * One verdict (admit, review, refuse), one exit code, and with --record one
 * file that says what was checked, at which commits and on which engine
 * release, and what was not checked. Each check runs as the command a person
 * would run, in a child process, so the gate cannot disagree with them.
 *
 * Network: what the three commands use (huggingface.co, www.neurarch.com).
 */
import { execFile, execFileSync, spawn } from 'node:child_process';
import { createHash, randomUUID } from 'node:crypto';
import { appendFileSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const SELF = fileURLToPath(new URL('./neurarch.mjs', import.meta.url));
const MAX_PROMPTS = 12;

const HELP = `neurarch gate: is what goes live what you tested, in one decision

  npx neurarch gate [paths...] [--gpu <card>] [--gpus N] [--record gate.json] [--ledger <file | url>]
      [--strict] [--json] [--vllm-version V] [--no-serve] [--no-template] [--no-summary]
      [--eval "<command>"]... [--eval-timeout SECONDS] [--cyclonedx bom.json]
      [--modelaudit [--modelaudit-timeout SECONDS]]
      [--override "<reason>"] [--repo R] [--commit SHA] [--ref REF] [--by NAME] [--run-url URL]

Runs, over the paths (default: the current directory):

  1. scan             every model the code and manifests pull, pinned or not,
                      and what changed since the pin
  2. serve-check      every launch line in those files (vllm serve, python -m
                      sglang.launch_server, ...) on the card you name with
                      --gpu, or the card a SkyPilot task asks for, which
                      wins over --gpu for that file. Launches on Ollama,
                      TensorRT-LLM (trtllm-serve), NVIDIA NIM, TGI and
                      llama.cpp are recognised and not modelled: each is
                      listed under Not checked and holds the verdict at review
  3. template-check   every model a launch serves: the prompt the engine sends
                      against the reference

With --modelaudit (or defaults: { modelaudit: true } in .neurarch.yml), step 1
also runs ModelAudit (github.com/promptfoo/modelaudit) when \`modelaudit\` is on
PATH, over the model files on this machine: weights, archives and chat
templates under the paths, and each pinned model's snapshot at that commit in
the local Hugging Face cache. Nothing is downloaded. Its critical and warning
issues join the security lane as high and medium, marked "modelaudit", next to
the scan's own. What it could not cover (its coverage limits, a pinned model
whose files are not in the cache, a model with no pin) is listed under Not
checked and holds the verdict at review. Not installed is "not run", never a
pass. The child process never sees OPENAI_* (ModelAudit's AI triage is off,
--no-triage) and its telemetry is off. --modelaudit-timeout bounds it (600 s).

then, with --eval, runs your own test of the model (the eval you already have)
and records what it returned. It adds them up:

  refuse   a high scan finding, a launch that will not start, or an --eval
           command that exited non-zero. Exit 1.
  review   nothing blocks, and there is something to read: a medium finding,
           a launch warning, a prompt that renders differently. Exit 0, or 1
           with --strict.
  admit    nothing above low, and everything was read. Exit 0.

A model the Hub does not answer for, or a launch whose config cannot be read,
is never admitted: the verdict is review at best, and --strict fails on it.

--record F writes what was checked as JSON: each model with the commit it is
pinned to or resolves to today, each launch with its card and the engine
release its defaults came from, each prompt comparison, every finding, and a
list of what was not checked and why. A manifest that hands the model to a
runtime as arguments (a KServe args list, a chart value) has no launch line:
it is scanned, the record says its launch was not checked, and like any check
that could not be read it holds the verdict at review.

--ledger F appends one line per run to a file (JSON lines): the verdict, each
model with its commit, each launch's engine release and card, each prompt's
template hash, the commit and CI run the gate ran on, and how many checks could
not be read. --ledger https://verifier.internal posts the same line to your
self-hosted verifier (POST /v1/gate), where GET /v1/ledger reads it next to the
admission webhook's decisions (NEURARCH_SELFHOST_TOKEN is sent as the bearer
token when set). --ledger https://www.neurarch.com/api/v1/gate writes to the hosted
admission record instead, with your API key (NEURARCH_API_KEY, nrk_...). A ledger write that fails is said out loud and
never changes the verdict. Line format:
https://www.neurarch.com/schema/admission-ledger-v1.json

--eval "<command>" runs a command you already use to test the model (a pytest
suite, lm-eval, promptfoo, a script that hits a staging endpoint) in a shell in
the current directory, after the three checks. Repeat it for several. The gate
does not judge the output: exit 0 passes, anything else refuses. It records the
command, its exit code, how long it took and the sha256 of what it printed, so
the record says what was tested as well as what was checked. A command that
times out (--eval-timeout, default 3600 s) or cannot start is not checked: the
verdict is review at best. When the three checks already refuse, the evals are
not run, since they may hold a GPU; the record says so.

--override "<reason>" lets a refuse or review through: the command exits 0, and
the record and the ledger line keep the gate's verdict, exit and reasons
unchanged and add override: { by, reason, at }. The reason is required (1 to
300 characters; anything else exits 2 before a check runs). by is GITHUB_ACTOR,
else GITLAB_USER_LOGIN, else git config user.email, else $USER, recorded as
given. NEURARCH_OVERRIDE="<reason>" does the same from a CI variable. On an
admit there is nothing to override and the record carries none.

The record and the ledger line name the change they ran on (subject: repo,
commit, ref, by, run URL). In GitHub Actions they come from GITHUB_REPOSITORY,
GITHUB_SHA, GITHUB_HEAD_REF or GITHUB_REF_NAME, GITHUB_ACTOR and the run's URL;
in GitLab CI from CI_PROJECT_PATH, CI_COMMIT_SHA, CI_COMMIT_REF_NAME,
GITLAB_USER_LOGIN and CI_JOB_URL; elsewhere the commit and branch come from git.
--repo, --commit (40 hex characters), --ref, --by and --run-url set them by hand
and win over what CI reports.

--cyclonedx F writes the record as a CycloneDX 1.6 BOM: every model as a
machine-learning-model component with its commit and findings (the same BOM
scan --cyclonedx writes), plus the decision in the BOM's metadata: the
verdict and why, what was not checked, each launch's engine release and card,
each chat template's sha256 and each eval's digests. For a security or GRC
tool that reads CycloneDX.

After the verdict it prints where you stand: each model the files reference
(file:line), whether it is pinned to a commit, and what the public change
record at neurarch.com/changes holds for it since the pin, or over the last 30
days when it is not pinned. A model the record does not track, or a record
that could not be read, is "not checked" with the reason. --json and --record
carry it under "standing". It never changes the verdict or the exit code;
--no-summary leaves it out. neurarch status prints it alone.

Without --gpu, and with no card in the file, step 2 still checks what does not
depend on a card (the parallel layout against the model's heads, the served
length against its context, the quantization against the checkpoint); memory
and fit are not checked, and the record says so. Nothing is run on a GPU and no weights are downloaded.
`;

const run = (argv) => new Promise((done) => {
  execFile(process.execPath, [SELF, ...argv], { maxBuffer: 256 * 1024 * 1024, env: { ...process.env, NO_COLOR: '1' } }, (err, stdout, stderr) => {
    done({ code: err ? (typeof err.code === 'number' ? err.code : 2) : 0, stdout, stderr });
  });
});
const json = (s) => { try { return JSON.parse(s); } catch { return null; } };
/** Why a sub-command gave no answer, in its own words: the first lines of stderr that are not the policy-default notices. */
const whyNot = (stderr) => (stderr || '').split('\n').map((x) => x.trim()).filter((x) => x && !x.startsWith('policy default:')).slice(0, 2).join(' ').slice(0, 200) || 'no answer';

/** The commands of a file: shell lines with continuations joined, and inline arrays (`command: ["vllm", "serve", ...]`, with `args:` on the next line). */
function commandsOf(text, L) {
  const out = [];
  const lines = text.replace(/\\\r?\n/g, ' ').split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (/^\s*#/.test(line)) continue;
    const arr = (s) => { const m = /\[(.*)\]\s*$/.exec(s ?? ''); if (!m) return null; const a = json(`[${m[1]}]`); return Array.isArray(a) && a.every((x) => typeof x === 'string') ? a : null; };
    const a = arr(line);
    if (a) {
      const next = /^\s*-?\s*args\s*:/.test(lines[i + 1] ?? '') ? arr(lines[i + 1]) : null;
      out.push(next ? [...a, ...next] : a);
      continue;
    }
    out.push(...L.shellCommands(line));
  }
  return out;
}

export async function gateCommand(args) {
  // The repository's .neurarch.yml defaults (the card a check assumes) apply to the gate as to every
  // other check. gate is dispatched before the CLI's policy setup, so without this a team that wrote
  // `defaults: { gpu: l4 }` saw "no card was given" from the one command CI runs.
  if (!args.some((a) => a === '--gpu' || a.startsWith('--gpu='))) {
    const { setup } = await import('./policy.mjs');
    const a = ['gate', ...args];
    await setup(a);
    args = a.slice(1);
  }
  const o = { paths: [], serve: true, template: true, summary: true, subject: {} };
  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    const val = (name) => { const eq = a.startsWith(`${name}=`) ? a.slice(name.length + 1) : undefined; return eq ?? (a === name ? args[++i] : undefined); };
    if (a === '-h' || a === '--help') { process.stdout.write(HELP); return 0; }
    if (a === '--json') o.json = true;
    else if (a === '--strict') o.strict = true;
    else if (a === '--no-serve') o.serve = false;
    else if (a === '--no-template') o.template = false;
    else if (a === '--no-summary') o.summary = false;
    else if (a === '--modelaudit') o.modelaudit = true;
    else if (a === '--no-modelaudit') o.modelaudit = false;
    else if (a === '--modelaudit-timeout' || a.startsWith('--modelaudit-timeout=')) o.modelauditTimeout = Number(val('--modelaudit-timeout'));
    else if (a === '--gpu' || a.startsWith('--gpu=')) o.gpu = val('--gpu');
    else if (a === '--gpus' || a.startsWith('--gpus=')) o.gpus = Number(val('--gpus'));
    else if (a === '--record' || a.startsWith('--record=')) o.record = val('--record');
    else if (a === '--ledger' || a.startsWith('--ledger=')) o.ledger = val('--ledger');
    else if (a === '--vllm-version' || a.startsWith('--vllm-version=')) o.vllmVersion = val('--vllm-version');
    else if (a === '--eval' || a.startsWith('--eval=')) { const v = val('--eval'); if (!v) { process.stderr.write('neurarch gate: --eval needs a command\n'); return 2; } (o.evals ??= []).push(v); }
    else if (a === '--eval-timeout' || a.startsWith('--eval-timeout=')) o.evalTimeout = Number(val('--eval-timeout'));
    else if (a === '--override' || a.startsWith('--override=')) { o.override = val('--override') ?? ''; if (o.override.startsWith('--')) o.override = ''; o.overrideGiven = true; }
    else if (a === '--repo' || a.startsWith('--repo=')) o.subject.repo = val('--repo');
    else if (a === '--commit' || a.startsWith('--commit=')) o.subject.commit = val('--commit') ?? '';
    else if (a === '--ref' || a.startsWith('--ref=')) o.subject.ref = val('--ref');
    else if (a === '--by' || a.startsWith('--by=')) o.subject.by = val('--by');
    else if (a === '--run-url' || a.startsWith('--run-url=')) o.subject.runUrl = val('--run-url');
    else if (a === '--cyclonedx' || a.startsWith('--cyclonedx=')) { o.bom = val('--cyclonedx'); if (!o.bom || o.bom.startsWith('-')) { process.stderr.write('neurarch gate: --cyclonedx needs a file path\n'); return 2; } }
    else if (a.startsWith('-')) { process.stderr.write(`neurarch gate: unknown flag ${a} (--help)\n`); return 2; }
    else o.paths.push(a);
  }
  if (!o.paths.length) o.paths.push('.');
  // The override is read before any check runs: a reason that cannot be recorded is a usage error, not a pass.
  if (!o.overrideGiven && process.env.NEURARCH_OVERRIDE != null && process.env.NEURARCH_OVERRIDE.trim() !== '') { o.override = process.env.NEURARCH_OVERRIDE; o.overrideGiven = true; o.overrideFromEnv = true; }
  if (o.overrideGiven) {
    const { overrideReasonError } = await import('../policy.bundle.mjs');
    const why = overrideReasonError(o.override);
    if (why) { process.stderr.write(`neurarch gate: ${why}${o.overrideFromEnv ? ' (from NEURARCH_OVERRIDE)' : ''}\n`); return 2; }
  }
  if (o.subject.commit != null && !/^[0-9a-f]{40}$/.test(o.subject.commit)) { process.stderr.write('neurarch gate: --commit must be a full 40-character commit sha\n'); return 2; }
  for (const k of ['repo', 'ref', 'by', 'runUrl']) if (k in o.subject && (!o.subject[k] || o.subject[k].startsWith('-'))) { process.stderr.write(`neurarch gate: --${k === 'runUrl' ? 'run-url' : k} needs a value\n`); return 2; }
  if (o.evalTimeout != null && !(o.evalTimeout > 0)) { process.stderr.write('neurarch gate: --eval-timeout must be a positive number of seconds\n'); return 2; }
  if (o.modelauditTimeout != null && !(o.modelauditTimeout > 0)) { process.stderr.write('neurarch gate: --modelaudit-timeout must be a positive number of seconds\n'); return 2; }
  if (o.modelaudit === undefined) o.modelaudit = (await (await import('./policy.mjs')).policyDefaults()).modelaudit === true;
  if (o.gpus != null && !(o.gpus >= 1)) { process.stderr.write('neurarch gate: --gpus must be a positive number\n'); return 2; }
  if ((args.includes('--record') || args.some((x) => x.startsWith('--record='))) && !o.record) { process.stderr.write('neurarch gate: --record needs a file path\n'); return 2; }
  // The card is checked here, the way serve-check checks it: an unknown card would otherwise reach every
  // launch, fail each one as unread, and come back as REVIEW exit 0 with the card list cut off.
  if (args.some((a) => a === '--gpu' || a.startsWith('--gpu='))) {
    const { resolveServeGpu } = await import('../engine.bundle.mjs');
    if (!o.gpu || o.gpu.startsWith('-') || !resolveServeGpu(o.gpu)) {
      process.stderr.write(`neurarch gate: unknown --gpu ${o.gpu ?? ''}: give a card id or an unambiguous prefix (h100, h200, b200, a100-80g, a100-40g, a40, gh200-96g, gh200-144g, rtx-pro-6000, ascend-910b, l40s, l4, t4, a10g)\n`);
      return 2;
    }
  }
  const L = await import('../policy.bundle.mjs');
  const notChecked = [];

  // 1. The exact weights and code.
  const scanned = await run(['scan', ...o.paths, '--json', ...(o.template ? [] : ['--no-template']), ...(o.vllmVersion ? ['--vllm-version', o.vllmVersion] : []), o.modelaudit ? '--modelaudit' : '--no-modelaudit', ...(o.modelaudit && o.modelauditTimeout ? ['--modelaudit-timeout', String(o.modelauditTimeout)] : [])]);
  const scan = json(scanned.stdout);
  if (!scan) { process.stderr.write(scanned.stderr || 'neurarch gate: the scan produced no result\n'); return 2; }
  const models = scan.models ?? [];
  // Hosted API models (OpenAI, Anthropic) the code names count too: one retired already is a call that fails.
  // ModelAudit's findings on files in the repository belong to no Hub model; those on a cached model are in its findings already.
  const maLocal = (scan.modelaudit?.findings ?? []).filter((f) => !f.model);
  const count = (sev) => [...models, ...(scan.hostedModels ?? []), { findings: maLocal }].reduce((n, m) => n + (m.findings ?? []).filter((f) => f.severity === sev && f.kind !== 'pin-current').length, 0);
  if (!scan.feed) notChecked.push('Recorded upstream changes since each pin: the change record could not be read.');
  // A model the Hub did not answer for was not checked, whatever severity the scan gives the line.
  const unreadModels = models.filter((m) => (m.findings ?? []).some((f) => f.kind === 'unreadable'));
  if (unreadModels.length) notChecked.push(`${unreadModels.length} model${unreadModels.length === 1 ? '' : 's'} the Hub did not answer for (private, gated without HF_TOKEN, renamed, deleted, or the Hub was unreachable or rate-limiting): ${unreadModels.slice(0, 4).map((m) => m.id).join(', ')}${unreadModels.length > 4 ? ', ...' : ''}. Nothing about ${unreadModels.length === 1 ? 'it' : 'them'} was checked.`);
  let unreadLaunches = 0;
  // A prompt the gate could not render is an answer it does not have: it counts as unread, so it can never ADMIT.
  let unreadPrompts = 0;
  // What ModelAudit could not cover, or that it did not run when it was asked for: absent, never a pass.
  const maUnread = scan.modelaudit ? scan.modelaudit.notChecked.length : 0;
  if (scan.modelaudit) notChecked.push(...scan.modelaudit.notChecked);
  if (scan.engineRecord?.unavailable) notChecked.push('What later engine releases changed: the engine release record could not be read.');

  // 2. A model that fits the GPU: every launch line in the files the scan read a model from.
  const files = [...new Set(models.flatMap((m) => (m.sites ?? []).map((s) => s.replace(/:\d+$/, ''))))];
  const launches = [];
  // Launches of engines the gate recognises and does not model (Ollama, TensorRT-LLM, NIM, TGI, llama.cpp), from
  // every file the scan read: each is listed under Not checked and counted unread, so it can never ADMIT silently.
  const notModelled = scan.launchesNotModelled ?? [];
  const notModelledFiles = new Set(notModelled.map((l) => l.file));
  let manifestsWithoutLaunch = 0;
  for (const file of files) {
    let text;
    try { text = readFileSync(resolve(file), 'utf8'); } catch { continue; }
    // A Python file launches vLLM offline too: LLM(...), EngineArgs(...), AsyncEngineArgs(...), as the vllm serve line with the same arguments.
    const found = [...L.launchesIn(commandsOf(text, L)), ...(/\.py$/i.test(file) ? L.pythonGateLaunches(text) : [])];
    if (!found.length) { if (/\.ya?ml$/i.test(file) && !notModelledFiles.has(file)) manifestsWithoutLaunch++; continue; }
    const acc = L.acceleratorsIn(text);
    const engineHere = L.engineIn(text);
    for (const launch of found) launches.push({ file, ...launch, // What the file asks for is more specific than the default given on the command line.
      card: (acc.card ?? o.gpu ?? null)?.toLowerCase() ?? null, gpus: acc.count ?? o.gpus ?? null, engineVersion: (launch.engine === 'vllm' ? o.vllmVersion : undefined) ?? (engineHere?.name === launch.engine ? engineHere.version : undefined) ?? null });
  }
  if (manifestsWithoutLaunch) notChecked.push(`Whether the launch starts and fits, for ${manifestsWithoutLaunch} manifest${manifestsWithoutLaunch === 1 ? '' : 's'} that hand${manifestsWithoutLaunch === 1 ? 's' : ''} the model to a runtime as arguments or chart values: there is no launch line to check.`);
  const checkedLaunches = [];
  if (!o.serve) notChecked.push('Whether any launch starts and fits: --no-serve.');
  else {
    notChecked.push(...L.notModelledNotes(notModelled));
    const noCard = launches.filter((l) => !l.card);
    // Without a card a launch is still checked for what does not depend on one (a TP size that does not
    // divide the heads, a served length past the model's context, a quantization the checkpoint contradicts);
    // only memory and fit wait for a card.
    if (noCard.length) notChecked.push(`Whether ${noCard.length} launch${noCard.length === 1 ? '' : 'es'} fit${noCard.length === 1 ? 's' : ''} the GPU (memory, the smallest card): no card was given. Pass --gpu <card> (and --gpus N). ${noCard.length === 1 ? 'Its' : 'Their'} layout, context and quantization were checked.`);
    for (const l of launches) {
      const r = await run(['serve-check', ...(l.card ? ['--gpu', l.card] : []), ...(l.gpus ? ['--gpus', String(l.gpus)] : []), ...(l.engineVersion ? [l.engine === 'vllm' ? '--vllm-version' : '--sglang-version', l.engineVersion] : []), '--json', '--cmd', l.command]);
      const rep = json(r.stdout);
      if (!rep) { unreadLaunches++; notChecked.push(`Whether \`${l.command.slice(0, 80)}\` (${l.file}) starts and fits: serve-check could not read it (${whyNot(r.stderr)}).`); continue; }
      // An engine variable that changes what the check predicts, and that it does not model: the launch was not fully read,
      // so it can never ADMIT on a prediction made as if the variable were absent.
      // A Python launch whose keyword arguments are not all literals in the file was checked on the ones that are.
      if (l.unresolved?.length) { unreadLaunches++; notChecked.push(`${l.unresolved.map((x) => `\`${x}\``).join(', ')} in the vLLM launch at ${l.file}${l.line ? `:${l.line}` : ''}: not a literal in the file, so the check ran without ${l.unresolved.length === 1 ? 'it' : 'them'}.`); }
      const envNot = (rep.environment ?? []).filter((e) => e.effect === 'not-modelled');
      if (envNot.length) { unreadLaunches++; for (const e of envNot) notChecked.push(`\`${e.name}=${e.value}\` on \`${l.command.slice(0, 80)}\` (${l.file}): ${e.what}`); }
      const findings = (rep.findings ?? []).filter((f) => f.severity !== 'info').map((f) => ({ severity: f.severity, rule: f.rule, title: f.title }));
      const mem = rep.memory;
      checkedLaunches.push({ file: l.file, command: l.command, engine: l.engine, engineVersion: rep.resolved?.engineVersion ?? l.engineVersion, engineVersionAssumed: !!rep.resolved?.engineVersionAssumed, card: l.card ?? rep.resolved?.gpu ?? null, gpus: l.gpus ?? rep.resolved?.gpus ?? null, modelId: l.modelId, ...(rep.environment?.length ? { environment: rep.environment.map((e) => ({ name: e.name, value: e.value, effect: e.effect })) } : {}), findings,
        // The launch's identity and what was predicted for it: what `neurarch ledger outcome` joins a benchmark of it on.
        revision: l.revision ?? null, tp: rep.resolved?.tp ?? null, pp: rep.resolved?.pp ?? null, maxModelLen: rep.resolved?.servedLen ?? null,
        blocked: findings.some((f) => f.severity === 'block'),
        predicted: mem ? { kvTokens: mem.tokenCapacity ?? null, kvBlocks: mem.pool?.numBlocks ?? null, maxConcurrency: mem.maxConcurrentFullLength ?? null } : null });
    }
  }

  // 3. A prompt that renders the same: every model a launch serves.
  const prompts = [];
  if (!o.template) notChecked.push('Whether each engine sends the prompt the reference sends: --no-template.');
  else {
    const served = [...new Map(launches.filter((l) => l.modelId).map((l) => [`${l.modelId}|${l.engine}|${l.revision ?? ''}`, l])).values()];
    if (served.length > MAX_PROMPTS) notChecked.push(`The prompt of ${served.length - MAX_PROMPTS} more served model${served.length - MAX_PROMPTS === 1 ? '' : 's'}: the gate renders the first ${MAX_PROMPTS}; run template-check on the rest.`);
    for (const l of served.slice(0, MAX_PROMPTS)) {
      // The template the launch will load: at the commit the launch itself pins, or at main when it pins none.
      // Not the first scanned reference to the same id: one model pinned at two commits in two files is two prompts.
      const pin = l.revision ?? undefined;
      const r = await run(['template-check', l.modelId, '--engine', l.engine, ...(pin ? ['--at', pin] : []), '--json']);
      const rep = json(r.stdout);
      if (rep?.verdict) prompts.push({ id: l.modelId, engine: l.engine, verdict: rep.verdict, ...(rep.at ? { at: rep.at } : {}), ...(rep.templateSha256 ? { templateSha256: rep.templateSha256 } : {}) });
      else { unreadPrompts++; notChecked.push(`The prompt of ${l.modelId}: template-check gave no answer (${whyNot(r.stderr)}).`); }
    }
  }

  const counts = {
    scan: { high: count('high'), medium: count('medium'), low: count('low') },
    serve: { block: checkedLaunches.reduce((n, l) => n + l.findings.filter((f) => f.severity === 'block').length, 0), warn: checkedLaunches.reduce((n, l) => n + l.findings.filter((f) => f.severity === 'warn').length, 0) },
    promptDiffers: prompts.filter((p) => p.verdict === 'different').length,
    // A manifest whose launch has no line to check was not checked: never ADMIT on it.
    unread: unreadModels.length + maUnread + unreadLaunches + unreadPrompts + (o.serve ? manifestsWithoutLaunch + notModelled.length : 0),
  };
  // 4. The team's own eval, after the checks: what was tested, not only what was read.
  let evals;
  if (o.evals?.length) {
    if (L.gateVerdict(counts).verdict === 'refuse') {
      notChecked.push(`The ${o.evals.length} --eval command${o.evals.length === 1 ? '' : 's'}: not run, because the checks above already refuse the change and an eval may hold a GPU.`);
    } else {
      evals = [];
      for (const command of o.evals) {
        if (!o.json) process.stderr.write(`neurarch gate: running --eval ${command}\n`);
        const e = await runEval(command, (o.evalTimeout ?? 3600) * 1000);
        evals.push(e);
        if (e.exit === null || e.exit === 127) {
          counts.unread++;
          notChecked.push(`--eval \`${command.slice(0, 80)}\`: ${e.timedOut ? `did not finish within ${o.evalTimeout ?? 3600} s` : 'could not start'}.`);
        }
      }
      counts.evalFailed = evals.filter((e) => e.exit !== null && e.exit !== 0 && e.exit !== 127).length;
    }
  }

  let version = '0';
  try { version = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8')).version; } catch { /* keep 0 */ }
  const git = (...a) => { try { return execFileSync('git', a, { stdio: ['ignore', 'pipe', 'ignore'], encoding: 'utf8' }).trim() || null; } catch { return null; } };
  const subject = L.resolveGateSubject(o.subject, process.env, { commit: () => git('rev-parse', 'HEAD'), ref: () => git('rev-parse', '--abbrev-ref', 'HEAD') });
  let record = L.buildGateRecord({
    version, strict: o.strict, at: new Date().toISOString(), paths: o.paths, counts, ...(evals ? { evals: evals.map(({ tail, ...e }) => e) } : {}),
    models: models.map((m) => ({ id: m.id, pinned: m.pinned ?? null, resolvedTo: m.mainSha ?? null, ...(m.adapterChecks?.[0]?.base ? { adapterOf: m.adapterChecks[0].base } : {}), sites: m.sites ?? [], findings: (m.findings ?? []).filter((f) => f.kind !== 'pin-current').map((f) => ({ lane: f.lane, severity: f.severity, kind: f.kind, message: f.message, ...(f.source ? { source: f.source } : {}) })) })),
    ...(scan.hostedModels?.length ? { hostedModels: scan.hostedModels.map((m) => ({ id: m.id, sites: m.sites ?? [], findings: (m.findings ?? []).map((f) => ({ lane: f.lane, severity: f.severity, kind: f.kind, message: f.message, ...(f.url ? { url: f.url } : {}) })) })) } : {}),
    launches: checkedLaunches.map(({ modelId, ...l }) => ({ ...l, ...(modelId ? { model: modelId } : {}) })),
    prompts, notChecked, subject,
    ...(scan.modelaudit ? { modelaudit: { ran: scan.modelaudit.ran, version: scan.modelaudit.version ?? null, ...(scan.modelaudit.reason ? { reason: scan.modelaudit.reason } : {}), files: scan.modelaudit.files ?? 0, findings: scan.modelaudit.findings.map((f) => ({ severity: f.severity, kind: f.kind, file: f.file, ...(f.model ? { model: f.model } : {}), message: f.message })) } } : {}),
  });
  // Where you stand against the change record: informational, read after the verdict is fixed, so nothing
  // it reads (or fails to read) can move the verdict or the exit code.
  if (o.summary) {
    try { record = { ...record, standing: await (await import('./status.mjs')).standingFor(models.filter((m) => !m.oci), { L }) }; } catch { /* the summary is never a reason to fail */ }
  }
  if (o.overrideGiven) record = L.withOverride(record, { reason: o.override, by: L.overrideBy(process.env, git('config', 'user.email')), at: new Date().toISOString() });
  const exitCode = L.gateProcessExit(record);
  if (o.record) writeFileSync(o.record, JSON.stringify(record, null, 2) + '\n');
  if (o.bom) {
    const serial = `urn:uuid:${randomUUID()}`;
    const bom = L.scanBom(models.map((m) => ({ id: m.id, pinned: m.pinned, mainSha: m.mainSha, sites: m.sites ?? [], codeRepos: m.codeRepos, findings: m.findings ?? [] })), { tool: 'neurarch', version, timestamp: record.at, serial });
    writeFileSync(o.bom, JSON.stringify(L.gateBom(bom, record), null, 2) + '\n');
  }
  // The ledger line: one per run, appended to a file or posted to the organisation's own verifier.
  // Like the verifier's own ledger, a failed write never changes the verdict; unlike a silent
  // failure, it is said on stderr and in the output, because a missing line is a hole in the record.
  let ledgerNote = '';
  if (o.ledger) {
    const row = L.gateLedgerRow(record, subject);
    try {
      if (/^https?:\/\//i.test(o.ledger)) {
        const url = /\/v1\/gate\/?$/.test(new URL(o.ledger).pathname) ? o.ledger : `${o.ledger.replace(/\/+$/, '')}/v1/gate`;
        const res = await fetch(url, { method: 'POST', headers: { 'content-type': 'application/json', ...((process.env.NEURARCH_SELFHOST_TOKEN || process.env.NEURARCH_API_KEY) ? { authorization: `Bearer ${process.env.NEURARCH_SELFHOST_TOKEN || process.env.NEURARCH_API_KEY}` } : {}) }, body: JSON.stringify(row), signal: AbortSignal.timeout(15_000) });
        if (!res.ok) throw new Error(`HTTP ${res.status} ${(await res.text().catch(() => '')).slice(0, 200)}`);
        ledgerNote = `Ledger: posted to ${url}`;
      } else {
        appendFileSync(o.ledger, JSON.stringify(row) + '\n');
        ledgerNote = `Ledger: appended to ${o.ledger}`;
      }
    } catch (e) {
      ledgerNote = `Ledger: NOT written (${e instanceof Error ? e.message : String(e)})`;
      process.stderr.write(`neurarch gate: the ledger line was not written to ${o.ledger}: ${e instanceof Error ? e.message : String(e)}. The verdict is unchanged.\n`);
    }
  }
  if (o.json) { process.stdout.write(JSON.stringify(record, null, 2) + '\n'); return exitCode; }

  const tty = process.stdout.isTTY && !process.env.NO_COLOR;
  const c = (code, s) => (tty ? `\u001b[${code}m${s}\u001b[0m` : String(s));
  const tone = { refuse: '31', review: '33', admit: '32' }[record.verdict];
  const out = process.stdout;
  out.write(`\n  ${c('1', 'neurarch gate')}  ${c(`1;${tone}`, record.verdict.toUpperCase())}  ${scan.files} file${scan.files === 1 ? '' : 's'}, ${models.length} model${models.length === 1 ? '' : 's'}, ${launches.length} launch${launches.length === 1 ? '' : 'es'}\n`);

  out.write(`\n  ${c('1', '1 · The exact weights and code')}   ${counts.scan.high} high, ${counts.scan.medium} medium, ${counts.scan.low} low\n`);
  for (const m of record.models) {
    const shown = m.findings.filter((f) => f.severity === 'high' || f.severity === 'medium');
    if (!shown.length) continue;
    out.write(`    ${m.id}${m.pinned ? ` @ ${m.pinned.slice(0, 12)}` : ' (not pinned)'}  ${c('2', m.sites.slice(0, 2).join(', '))}\n`);
    for (const f of shown) out.write(`      ${c(f.severity === 'high' ? '31' : '33', f.severity.padEnd(6))} ${f.message.length > 220 ? `${f.message.slice(0, 217)}...` : f.message}\n`);
  }
  // A hosted model's finding is counted above, so it is printed here too: a REVIEW must show its reason.
  for (const m of record.hostedModels ?? []) {
    const shown = m.findings.filter((f) => f.severity === 'high' || f.severity === 'medium');
    if (!shown.length) continue;
    out.write(`    ${m.id} (hosted API)  ${c('2', m.sites.slice(0, 2).join(', '))}\n`);
    for (const f of shown) out.write(`      ${c(f.severity === 'high' ? '31' : '33', f.severity.padEnd(6))} ${f.message.length > 220 ? `${f.message.slice(0, 217)}...` : f.message}\n`);
  }
  if (record.modelaudit) {
    const m = record.modelaudit;
    out.write(`    ${c('1', 'ModelAudit')}  ${m.ran ? `${m.version ? `${m.version}, ` : ''}${m.files} file${m.files === 1 ? '' : 's'}, ${m.findings.length} finding${m.findings.length === 1 ? '' : 's'}` : c('33', `not run (${m.reason ?? 'no report'}), see Not checked`)}\n`);
    for (const f of maLocal) out.write(`      ${c(f.severity === 'high' ? '31' : '33', f.severity.padEnd(6))} ${f.message.length > 220 ? `${f.message.slice(0, 217)}...` : f.message}\n`);
  }

  out.write(`\n  ${c('1', '2 · A model that fits the GPU')}    ${checkedLaunches.length} of ${launches.length} launch${launches.length === 1 ? '' : 'es'} checked, ${counts.serve.block} blocker${counts.serve.block === 1 ? '' : 's'}, ${counts.serve.warn} warning${counts.serve.warn === 1 ? '' : 's'}${notModelled.length ? `, ${notModelled.length} on an engine that is not modelled (under Not checked)` : ''}\n`);
  for (const l of record.launches) {
    out.write(`    ${l.file}  ${c('2', `${l.card ? `${l.gpus ?? 1} x ${l.card}` : 'no card'}${l.engineVersion ? `, ${l.engineVersion}${l.engineVersionAssumed ? ' (assumed: the file states none)' : ''}` : ''}`)}\n    ${c('2', l.command.length > 150 ? `${l.command.slice(0, 147)}...` : l.command)}\n`);
    for (const f of l.findings) out.write(`      ${c(f.severity === 'block' ? '31' : '33', f.severity.padEnd(6))} ${f.title}\n`);
    if (!l.findings.length) out.write(`      ${c('32', 'clear')}\n`);
  }

  out.write(`\n  ${c('1', '3 · A prompt that renders the same')}  ${prompts.length} model${prompts.length === 1 ? '' : 's'} rendered, ${counts.promptDiffers} differ${counts.promptDiffers === 1 ? 's' : ''}\n`);
  for (const p of prompts) out.write(`    ${p.id}  ${c(p.verdict === 'different' ? '33' : '32', p.verdict)} ${c('2', `(reference against ${p.engine})`)}\n`);

  if (record.evals) {
    out.write(`\n  ${c('1', '4 · Your own eval')}  ${record.evals.length} command${record.evals.length === 1 ? '' : 's'}, ${counts.evalFailed} failed\n`);
    for (const e of evals) {
      const word = e.exit === 0 ? c('32', 'pass') : e.exit === null ? c('33', e.timedOut ? 'timed out' : 'did not run') : e.exit === 127 ? c('33', 'did not run') : c('31', `fail (exit ${e.exit})`);
      out.write(`    ${word}  ${e.command.length > 120 ? `${e.command.slice(0, 117)}...` : e.command}  ${c('2', `${(e.durationMs / 1000).toFixed(1)} s, output ${e.outputSha256.slice(0, 12)}`)}\n`);
      if (e.exit !== 0 && e.tail) out.write(e.tail.split('\n').map((l) => `      ${c('2', l)}`).join('\n') + '\n');
    }
  }
  if (notChecked.length) {
    out.write(`\n  ${c('1', 'Not checked')}\n`);
    for (const n of notChecked) out.write(`    ${n}\n`);
  }
  out.write(`\n  ${c(`1;${tone}`, record.verdict.toUpperCase())}${record.because.length ? `: ${record.because.join(', ')}` : ': nothing above low'}. ${record.override ? `The gate's exit would be ${record.exit}.` : `Exit ${record.exit}.`}${o.record ? `  Record: ${o.record}` : ''}\n`);
  if (record.override) out.write(`  ${c('1;35', 'OVERRIDDEN')} by ${record.override.by ?? 'nobody recorded'}: ${record.override.reason}. The verdict stays ${record.verdict.toUpperCase()} in the record; exit 0.\n`);
  else if (o.overrideGiven) out.write(`  --override given, but the verdict is ADMIT: nothing to override, none recorded.\n`);
  if (ledgerNote) out.write(`  ${ledgerNote}\n`);
  if (record.standing) out.write(`\n${L.standingText(record.standing, c).join('\n')}\n\n`);
  out.write(`  ${c('2', 'Each part is the command it names; run scan, serve-check or template-check for the full detail.')}\n\n`);
  return exitCode;
}

/**
 * Runs one --eval command in a shell in the current directory. Output is hashed, not stored: the record
 * says what was tested and lets two runs be compared, and the last lines are shown only on a failure.
 */
function runEval(command, timeoutMs) {
  return new Promise((done) => {
    const started = Date.now();
    const hash = createHash('sha256');
    let tail = '';
    const keep = (b) => { hash.update(b); tail = (tail + b.toString('utf8')).slice(-4000); };
    let child;
    const commandSha256 = createHash('sha256').update(command).digest('hex');
    try { child = spawn(command, { shell: true, stdio: ['ignore', 'pipe', 'pipe'] }); } catch { done({ command, commandSha256, exit: null, durationMs: 0, outputSha256: hash.digest('hex'), tail: '' }); return; }
    let timedOut = false;
    const timer = setTimeout(() => { timedOut = true; child.kill('SIGKILL'); }, timeoutMs);
    child.stdout.on('data', keep);
    child.stderr.on('data', keep);
    let finished = false;
    const finish = (code) => {
      if (finished) return; // 'error' and 'close' can both fire; the digest is taken once
      finished = true;
      clearTimeout(timer);
      done({ command, commandSha256, exit: timedOut ? null : code, durationMs: Date.now() - started, outputSha256: hash.digest('hex'), ...(timedOut ? { timedOut: true } : {}), tail: tail.trimEnd().split('\n').slice(-8).join('\n') });
    };
    child.on('error', () => finish(null));
    child.on('close', (code) => finish(typeof code === 'number' ? code : null));
  });
}
