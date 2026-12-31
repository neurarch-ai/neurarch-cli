#!/usr/bin/env node
/**
 * neurarch: the release gate for the models you run yourself, and the sizing
 * checks underneath it (what a GPU job needs before it takes a reservation).
 *
 *   npx neurarch Qwen/Qwen3-8B              # layer table + derived vs published
 *   npx neurarch openai/clip-vit-base-patch32 --json
 *   npx neurarch --layers bert-base-uncased # full layer table, not the head
 *   npx neurarch Qwen/Qwen3-8B --data 3M --gpu h100   # what one run would cost
 *   npx neurarch Qwen/Qwen3-8B --data 3M --batch 8 --attention eager   # ... sized for that batch and kernel
 *   npx neurarch Qwen/Qwen3-8B --batch 8 --seq-len 8192                # training peak at that length, no price
 *   npx neurarch Qwen/Qwen3-8B --inference --batch 4 --seq-len 4096 --gen 512   # weights + KV cache, which cards hold it
 *   npx neurarch Qwen/Qwen3-8B --lora-targets         # which modules a LoRA can sit on
 *   npx neurarch bert-base-uncased --seq-len 1024 --tokenizer-size 30524   # will this data crash it after it gets the GPU
 *   npx neurarch rightsize jobs.csv                   # requested vs needed GPU over past jobs
 *   npx neurarch layout Qwen/Qwen3-8B --tp 4 --pp 4 --dp 8 --global-batch 512 --seq-len 4096   # is this parallel split legal and balanced
 *   npx neurarch serve-check Qwen/Qwen3-8B --gpu l4 --gpus 4 -- vllm serve Qwen/Qwen3-8B -tp 4 --max-model-len 32768   # will this serving launch start and hold what it promises
 *
 * The number this exists to print is the second one: parameters derived from
 * `config.json` alone, next to `safetensors.total` from the published
 * checkpoint. One is what we reconstructed, the other is what is in the file.
 * Everything else on the screen is only worth reading if those two agree.
 *
 * Zero dependencies; the engine is bundled. Set HF_TOKEN for gated repos.
 */
import { checkParity, checkRevision, renderConformanceText, weightsDiff, renderWeightsDiffText, robotCheck, renderRobotCheckText, inspectHFModel, keyFor, AGREE_TOLERANCE, priceHFModel, parseHumanSize, PREFLIGHT_GPUS, specFromFlags, renderLoraText, rightsize, renderMarkdown, headline, applyPrices, DEFAULT_CARDS, oomReport, renderOomText, readAttention, attentionPhrase, readSeqLen, DEFAULT_SEQ_LEN, inferHFModel, readInferencePrecision, INFERENCE_PRECISIONS, DEFAULT_GEN_TOKENS, DEFAULT_INFERENCE_BATCH, CHANGE_HEADROOM, storedTwiceSentence, dataFitHFModel, layoutHFModel, readLayout, readHistogram, renderLayoutText, resolveLayoutGpu, serveCheckHFModel, resolveServeGpu, parseServeCommand, readSampler, renderServeText, SERVE_ENGINES, readReceiptInput, buildReceipt, renderReceiptText, predictionFromReport } from '../engine.bundle.mjs';
// Node writes to a pipe asynchronously on POSIX, and every command here ends in process.exit(), which
// drops whatever has not drained: piped output stopped at exactly 64 KiB. `neurarch gate` reads `scan
// --json` through a pipe, so on a large repository it printed "the scan produced no result", and
// `scan --json | jq` failed the same way. Blocking writes make every exit path safe at once.
for (const s of [process.stdout, process.stderr]) s._handle?.setBlocking?.(true);
import { setup as policySetup, finish as policyFinish, policyCommand } from './policy.mjs';
import { setup as attestSetup, finish as attestFinish, finishPolicyApply } from './attest.mjs';
/** The channel tag on every link this program prints. `docs/DISTRIBUTION.md`
 *  has asked for one since the first release: without it a visit from a tool
 *  and a visit from a search result are the same row, and "which channel brings
 *  people" has no answer. The landing pages read it off the query string and
 *  send it to /api/metrics/visit; an untagged link is a visit we cannot
 *  attribute to anything, ever, because nothing else in the request says. */
const SOURCE = 'cli';

const RESET = '[0m';
const tty = process.stdout.isTTY && !process.env.NO_COLOR;
const c = (code, s) => (tty ? `[${code}m${s}${RESET}` : String(s));
const bold = (s) => c('1', s);
const dim = (s) => c('2', s);
const green = (s) => c('32', s);
const yellow = (s) => c('33', s);
const red = (s) => c('31', s);

function humanParams(n) {
  if (!Number.isFinite(n)) return 'n/a';
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return String(n);
}

/** "A100 (40GB)" -> "a100-40gb", so a card can be typed without brackets. */
const gpuSlug = (name) => name.toLowerCase().replace(/[()]/g, '').replace(/\s+/g, '-');
/**
 * The id a person types for a card, the spelling every command takes (serve-check, layout and this
 * sizing path): `t4`, `a100-40g`. The memory stays only where it tells two cards apart. The help used
 * to list `t4-16gb`, which only this path accepts.
 */
const gpuId = (name) => {
  const base = name.split(' (')[0].toLowerCase();
  const shared = PREFLIGHT_GPUS.filter((g) => g.name.split(' (')[0].toLowerCase() === base).length > 1;
  return shared ? `${base}-${/\((\d+)GB\)/i.exec(name)?.[1] ?? ''}g` : base;
};

/**
 * `--gpu a100-40gb` -> the run options pre-flight prices with, or undefined.
 *
 * One resolver for the text path and the --json path: two of these drift, and
 * the drift is silent because both still print a plausible number.
 */
function gpuFromFlag(arg) {
  if (arg == null) return undefined;
  const norm = (x) => String(x).toLowerCase().replace(/[^a-z0-9]/g, '');
  const want = norm(arg);
  const exact = PREFLIGHT_GPUS.find((g) => norm(gpuSlug(g.name)) === want);
  if (exact) return { gpu: exact.name };
  // "t4" should work; "a100" should not silently pick one of the two cards
  // whose prices differ by 19%. One prefix match is an answer, two is a
  // question, and a question is not something to resolve by array order.
  const prefixed = PREFLIGHT_GPUS.filter((g) => norm(gpuSlug(g.name)).startsWith(want));
  if (prefixed.length === 1) return { gpu: prefixed[0].name };
  if (prefixed.length > 1) return { ambiguous: prefixed.map((g) => gpuId(g.name)) };
  return null;
}

const args = process.argv.slice(2);
if (args.length === 1 && (args[0] === '--version' || args[0] === '-v')) {
  const { readFileSync } = await import('node:fs');
  process.stdout.write(`${JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8')).version}\n`);
  process.exit(0);
}
// scan: a dependency scan for the models a repository pulls, see ./scan.mjs. Dispatched before
// attestSetup, which takes `--cyclonedx F` out of argv for the pre-check commands: scan has its own
// `--cyclonedx` (the model BOM), and in 0.4.0 the global parser swallowed it and no file was written.
if (args[0] === 'scan') process.exit(await (await import('./scan.mjs')).scanCommand(args.slice(1), { checkRevision }));
// watch: what changed upstream since each pinned model, as a scheduled alert (one GitHub issue per model), see ./watch.mjs.
if (args[0] === 'watch') process.exit(await (await import('./watch.mjs')).watchCommand(args.slice(1)));
// mcp: the MCP server under the same name, stdio passed through, see ./mcp.mjs. Nothing may print first.
if (args[0] === 'mcp') process.exit(await (await import('./mcp.mjs')).mcpCommand(args.slice(1)));
// gate: scan, serve-check and template-check as one decision with one record, see ./gate.mjs. It runs each as a child process.
if (args[0] === 'gate') process.exit(await (await import('./gate.mjs')).gateCommand(args.slice(1)));
// status: where each model the code pulls stands against the public change record, see ./status.mjs. gate prints the same after its verdict.
if (args[0] === 'status') process.exit(await (await import('./status.mjs')).statusCommand(args.slice(1)));
// ledger export / ledger live / ledger outcome: the admission record as CSV, JSON or an audit pack, and what is live per repository and model, see ./ledger.mjs.
if (args[0] === 'ledger') process.exit(await (await import('./ledger.mjs')).ledgerCommand(args.slice(1)));
// `--attest` / `--cyclonedx`: the run as an in-toto record and an ML-BOM fragment, see ./attest.mjs.
const att = attestSetup(args);
// `.neurarch.yml`, waivers, baselines, SARIF: see ./policy.mjs. Inert when the repo has none of them.
if (args[0] === 'policy') process.exit(await policyCommand(args.slice(1), att.active ? { onApply: (input, ev, st) => { att.argv = [...args]; return finishPolicyApply(att, st, input, ev); } } : undefined));
const pol = await policySetup(args);
att.argv = [...args];
/** Policy first (it may change the exit code), then the record of what the run concluded. */
const finish = async (run, code) => attestFinish(att, pol, run, await policyFinish(pol, run, code));
// pin-check: Hugging Face downloads not pinned to a commit (Bandit B615), see ./pinCheck.mjs.
// weights-diff: what differs between two local checkpoints, from the bytes, see ./weightsDiff.mjs.
if (args[0] === 'weights-diff') process.exit((await import('./weightsDiff.mjs')).weightsDiffCommand(args.slice(1), weightsDiff, renderWeightsDiffText));
// robot-check: do a LeRobot policy's files agree on how its actions are normalized, see ./robotCheck.mjs.
if (args[0] === 'robot-check') process.exit(await (await import('./robotCheck.mjs')).robotCheckCommand(args.slice(1), robotCheck, renderRobotCheckText));
if (args[0] === 'pin-check') process.exit(await (await import('./pinCheck.mjs')).pinCheckCommand(args.slice(1), pol, policyFinish));
// template-check: the prompt an engine sends against the reference, or across two revisions, see ./templateCheck.mjs.
if (args[0] === 'template-check') process.exit(await (await import('./templateCheck.mjs')).templateCheckCommand(args.slice(1), { checkParity, checkRevision, renderConformanceText }));

// ── oom: why a job ran out of GPU memory, and the least invasive fix ─────────
//
// Reads the CUDA OOM message from a file or stdin; with --model and --batch it
// sizes the job with the same plan and compares the prediction to the card.
if (args[0] === 'oom') {
  const rest = args.slice(1);
  const o = {};
  const pos = [];
  for (let i = 0; i < rest.length; i++) {
    const a = rest[i];
    const eq = /^--(model|batch|seq-len|step|attention|gen|precision)=(.*)$/.exec(a);
    if (eq) { o[eq[1]] = eq[2]; continue; }
    if (['--model', '--batch', '--seq-len', '--step', '--attention', '--gen', '--precision'].includes(a)) { o[a.slice(2)] = rest[++i]; continue; }
    if (a === '--json') { o.json = true; continue; }
    if (a === '--inference') { o.inference = true; continue; }
    if (a === '-h' || a === '--help') { o.help = true; continue; }
    pos.push(a);
  }
  if (o.help) {
    process.stdout.write(`neurarch oom: why a job ran out of GPU memory, and the least invasive fix

  npx neurarch oom error.txt --model Qwen/Qwen3-0.6B --batch 16 --seq-len 2048 [--step 0] [--attention sdpa|flash|eager] [--json]
  python train.py 2>&1 | npx neurarch oom - --model ./model.neurarch.json --batch 16
  npx neurarch oom error.txt --inference --model Qwen/Qwen3-8B --batch 4 --seq-len 4096 --gen 512 [--precision bf16|fp16|fp32|int8|int4]

--inference compares the message with the inference peak (weights at the
precision, plus the KV cache at prompt + generated tokens) instead of the
training peak; --seq-len is then the prompt length.

The message is the text PyTorch prints with torch.OutOfMemoryError (either the
1.x or the 2.x wording). Without --model it reads the message alone: enough for
fragmentation or another process, not enough to say the job is too big.
`);
    process.exit(0);
  }
  const { readFile } = await import('node:fs/promises');
  let text = '';
  try {
    text = pos[0] && pos[0] !== '-' ? await readFile(pos[0], 'utf8') : await new Promise((res, rej) => { let s = ''; process.stdin.setEncoding('utf8'); process.stdin.on('data', d => { s += d; }); process.stdin.on('end', () => res(s)); process.stdin.on('error', rej); });
  } catch (e) {
    process.stderr.write(`${red('cannot read')} ${pos[0] ?? 'stdin'}: ${e.message}\n`);
    process.exit(2);
  }
  const precision = readInferencePrecision(o.precision);
  if (precision === null) {
    process.stderr.write(`${red('unknown --precision')} ${o.precision}. One of: ${INFERENCE_PRECISIONS.join(', ')}\n`);
    process.exit(2);
  }
  const r = await oomReport(text, {
    model: o.model,
    inference: o.inference ? { genTokens: o.gen != null ? Number(o.gen) : undefined, precision } : undefined,
    batch: o.batch != null ? Number(o.batch) : undefined,
    seqLen: o['seq-len'] != null ? Number(o['seq-len']) : null,
    step: o.step != null ? Number(o.step) : null,
    attention: o.attention,
  });
  if (r.error) process.stderr.write(`${red('model not sized')}: ${r.error}\n`);
  process.stdout.write(o.json ? JSON.stringify(r, null, 2) + '\n' : renderOomText(r.diagnosis));
  process.exit(r.diagnosis.message ? 0 : 1);
}

// ── layout: is this parallel split legal, balanced, and worth running ────────
//
// TP / PP / DP (and CP / EP) for one model, checked before launch: legality,
// per-stage compute balance (the last stage carries the LM head and the loss),
// the pipeline bubble, per-stage memory, and, with a histogram, how uneven
// sequence lengths stall the DP ranks. Every number is derived from the graph;
// the check is src/utils/parallelLayout.ts through the bundle.
if (args[0] === 'layout') {
  const rest = args.slice(1);
  const L = {};
  const pos = [];
  const VAL = ['tp', 'pp', 'dp', 'cp', 'ep', 'gpus', 'gpu', 'micro', 'global-batch', 'grad-accum', 'seq-len', 'schedule', 'virtual', 'layers', 'zero', 'seq-hist'];
  for (let i = 0; i < rest.length; i++) {
    const a = rest[i];
    const eq = /^--([a-z-]+)=(.*)$/.exec(a);
    if (eq && VAL.includes(eq[1])) { L[eq[1]] = eq[2]; continue; }
    if (a.startsWith('--') && VAL.includes(a.slice(2))) { L[a.slice(2)] = rest[++i]; continue; }
    if (a === '--json') { L.json = true; continue; }
    if (a === '--fsdp') { L.fsdp = true; continue; }
    if (a === '--recompute' || a === '--activation-checkpointing') { L.recompute = true; continue; }
    if (a === '--embedding-as-layer') { L.embLayer = true; continue; }
    if (a === '--loss-as-layer') { L.lossLayer = true; continue; }
    if (a === '--fused-ce') { L.fusedCe = true; continue; }
    if (a === '-h' || a === '--help') { L.help = true; continue; }
    pos.push(a);
  }
  if (L.help || pos.length !== 1) {
    process.stdout.write(`neurarch layout: is this way of splitting the job across GPUs legal, balanced, and worth running

  npx neurarch layout <hf-id | graph.json> --tp 4 --pp 4 --dp 8 --micro 1 --global-batch 512 --seq-len 4096
      [--gpu h100] [--gpus 128] [--cp 2] [--ep 8] [--grad-accum 64]
      [--schedule 1f1b|interleaved --virtual 2] [--layers 7,8,8,9]
      [--zero 0|1|2|3 | --fsdp] [--recompute] [--embedding-as-layer] [--loss-as-layer] [--fused-ce]
      [--seq-hist hist.csv] [--json]

Checks: world size and TP / EP / CP divisibility (block), per-stage balance
with a rebalanced --layers, the pipeline bubble, per-stage memory on the card,
and with --seq-hist (CSV of len,count) how much the slowest DP rank waits on
uneven sequence lengths. Stage time is predicted, not timed: each matmul at up
to 40% of the card's peak, less when short (a curve fitted to measured kernels
on H100, L4, A100, V100, T4), plus memory-bound bytes (norms, elementwise, the
fp32 loss) at 80% of its bandwidth; step time simulates the 1F1B or
interleaved schedule at your microbatch count. --fused-ce says the loss never holds fp32
logits (Liger, chunked CE). Exits 1 when a check blocks.
`);
    process.exit(L.help ? 0 : 2);
  }
  const raw = {
    tp: L.tp, pp: L.pp, dp: L.dp, cp: L.cp, ep: L.ep, num_gpus: L.gpus, gpu: L.gpu,
    micro_batch: L.micro ?? 1, global_batch: L['global-batch'], grad_accum: L['grad-accum'],
    seq_len: L['seq-len'] ?? DEFAULT_SEQ_LEN, schedule: L.schedule, virtual_stages: L.virtual,
    layers_per_stage: L.layers, zero_stage: L.zero,
    ...(L.fsdp ? { fsdp: true } : {}), ...(L.recompute ? { activation_checkpointing: true } : {}),
    ...(L.embLayer ? { embedding_on_first: false } : {}), ...(L.lossLayer ? { head_on_last: false } : {}),
    ...(L.fusedCe ? { fused_cross_entropy: true } : {}),
  };
  for (const k of Object.keys(raw)) if (raw[k] == null) delete raw[k];
  const layout = readLayout(raw);
  if (layout.error) {
    const FLAG = { micro_batch: 'micro', num_gpus: 'gpus', virtual_stages: 'virtual', layers_per_stage: 'layers', zero_stage: 'zero' };
    process.stderr.write(`${red('bad flag')}: ${layout.error.replace(/`layout\.([a-z_]+)`/, (_, n) => `--${FLAG[n] ?? n.replace(/_/g, '-')}`)}\n`);
    process.exit(2);
  }
  if (L.gpu != null && !resolveLayoutGpu(L.gpu)) {
    process.stderr.write(`${red('unknown --gpu')} ${L.gpu}: give a card id or an unambiguous prefix (h100, h200, b200, a100-80g, a100-40g, l40s, ...)\n`);
    process.exit(2);
  }
  if (L['seq-hist']) {
    const { readFile } = await import('node:fs/promises');
    let text;
    try { text = await readFile(L['seq-hist'], 'utf8'); } catch (e) {
      process.stderr.write(`${red('cannot read')} --seq-hist ${L['seq-hist']}: ${e.message}\n`);
      process.exit(2);
    }
    const h = readHistogram(text);
    if (h.error) { process.stderr.write(`${red('--seq-hist')} ${h.error}\n`); process.exit(2); }
    layout.seqLenHistogram = h.histogram;
  }
  const r = await layoutHFModel(pos[0], layout);
  if (r.error) { process.stderr.write(`${red('cannot read')} ${pos[0]}: ${r.error}\n`); process.exit(2); }
  const blocked = r.report.findings.some((f) => f.severity === 'block');
  if (L.json) {
    process.stdout.write(JSON.stringify({ model: pos[0], layout, ...r.report }, null, 2) + '\n');
  } else {
    const text = renderLayoutText(r.report, r.name)
      .replace(/^ {2}block (.*)$/gm, (_, t) => `  ${red('block')} ${bold(t)}`)
      .replace(/^ {2}warn {2}(.*)$/gm, (_, t) => `  ${yellow('warn ')} ${t}`)
      .replace(/ NO$/gm, ` ${red('NO')}`);
    process.stdout.write(text);
  }
  process.exit(await finish({ command: 'layout', model: pos[0], layout: r.report, layoutSpec: layout, gpu: L.gpu, json: L.json }, blocked ? 1 : 0));
}

// ── serve-check: will this vLLM / SGLang / llama.cpp launch start ────────────
//
// Reads the launch command (after `--`, or --cmd "<string>"), the model's
// config.json, tokenizer_config.json, chat_template.jinja and
// generation_config.json from the Hub, and the card. The check is
// src/utils/serveConfigCheck.ts through the bundle.
if (args[0] === 'serve-check') {
  const dd = args.indexOf('--', 1);
  const rest = dd >= 0 ? args.slice(1, dd) : args.slice(1);
  const after = dd >= 0 ? args.slice(dd + 1) : null;
  const S = {};
  const pos = [];
  const VAL = ['engine', 'gpu', 'gpus', 'cmd', 'against', 'sampler', 'vllm-version', 'sglang-version', 'receipt', 'gpu-mem', 'gpu-mem-used'];
  for (let i = 0; i < rest.length; i++) {
    const a = rest[i];
    const eq = /^--([a-z-]+)=(.*)$/.exec(a);
    if (eq && VAL.includes(eq[1])) { S[eq[1]] = eq[2]; continue; }
    if (a.startsWith('--') && VAL.includes(a.slice(2))) { S[a.slice(2)] = rest[++i]; continue; }
    if (a === '--json') { S.json = true; continue; }
    if (a === '-h' || a === '--help') { S.help = true; continue; }
    pos.push(a);
  }
  const cmd = after && after.length ? after : S.cmd;
  if (S.help || !cmd) {
    process.stdout.write(`neurarch serve-check: will this serving launch start, hold what it promises, and serve the model as published

  npx neurarch serve-check <hf-id | graph.json> [--engine vllm|sglang|llamacpp] --gpu h100 [--gpus 4]
      [--vllm-version 0.19.1 | --sglang-version 0.5.22] [--against <old-hf-id>]
      [--gpu-mem <GiB>] [--gpu-mem-used <GiB>]
      [--sampler temperature=0.7,top_p=0.8] [--receipt <startup plan | dir | vLLM log>] [--json] -- <launch command>
  npx neurarch serve-check <hf-id> --gpu l4 --cmd "vllm serve Qwen/Qwen3-8B -tp 4 --max-model-len 32768"

The launch command is the one you would run: vllm serve ..., python -m
sglang.launch_server ..., or llama-server -m x.gguf .... The model id is
optional when the command names a Hugging Face repo (vLLM / SGLang); for
llama.cpp give the original repo id, since a .gguf file carries no config.json.

Checks: TP / PP / DP / EP legality against the heads, KV heads, FFN and expert
widths and the GPU count; the served length against max_position_embeddings and
rope_scaling; memory per GPU with the engine's own arithmetic (vLLM's KV cache
blocks per attention type and the reserve it takes first, SGLang's
mem_fraction_static formula, llama.cpp's cells and the GGUF header), predicting
the "GPU KV cache size" and "Maximum concurrency" lines; the quant method
against each engine release's own minimum compute capability; the vLLM recipe
for the model (parsers, trust-remote-code, min version); the chat template and
sampler defaults against generation_config.json. Defaults that changed between
releases (gpu_memory_utilization 0.9 -> 0.92 and CUDA graphs counted, both in
vLLM 0.20.0) follow --vllm-version, or the newest release the tables were read
from, and the report says which. --against diffs the config of the model being
replaced. Everything is predicted from files, not measured; template checks do
not render a conversation. Exits 1 when a check blocks.

Cards: the app's table plus a40, gh200-96g, gh200-144g, rtx-pro-6000 and
ascend-910b (memory only; no CUDA checks). --gpu-mem <GiB> sets the card's total
as torch reports it (the figure vLLM multiplies by --gpu-memory-utilization),
on top of --gpu or alone for a card not in the table. --gpu-mem-used <GiB> is
memory other processes already hold on each GPU. vLLM's --kv-cache-memory-bytes
is read from the launch command. When the repo publishes
model.safetensors.index.json, the weights derived from config.json are compared
with its total_size; past 10% apart the published size is used and the report
says so.

--receipt prints what vLLM measured next to the prediction: a startup plan
(VLLM_ENABLE_STARTUP_PLAN=1 writes {VLLM_CACHE_ROOT}/startup_plan/startup_plan_<fp>.json,
vLLM >= 0.26; give a file or the directory, ranks are read together) or a startup
log. A plan vLLM itself would ignore (wrong schema, a fingerprint that does not
match its name, a non-positive size, a baseline above this card's memory) is
named and not quoted. A log's vLLM version is used when --vllm-version is not given.
`);
    process.exit(S.help ? 0 : 2);
  }
  const parsed = parseServeCommand(cmd, S.engine ? (S.engine === 'llama.cpp' ? 'llamacpp' : S.engine) : undefined);
  if (S.engine && !SERVE_ENGINES.includes(S.engine === 'llama.cpp' ? 'llamacpp' : S.engine)) {
    process.stderr.write(`${red('unknown --engine')} ${S.engine}. One of: ${SERVE_ENGINES.join(', ')}\n`);
    process.exit(2);
  }
  if (!parsed.engine) {
    process.stderr.write(`${red('cannot tell the engine')} from the command; pass --engine vllm|sglang|llamacpp\n`);
    process.exit(2);
  }
  const ref = pos[0] ?? (parsed.engine !== 'llamacpp' && parsed.args.model && /^[\w.-]+\/[\w.-]+$/.test(parsed.args.model) ? parsed.args.model : null);
  if (!ref) {
    process.stderr.write(`${red('no model')}: give the Hugging Face id (or graph.json) before the flags${parsed.engine === 'llamacpp' ? '; a .gguf file carries no config.json, so name the repo it was converted from' : ''}\n`);
    process.exit(2);
  }
  const gpuMem = S['gpu-mem'] != null ? Number(S['gpu-mem']) : undefined;
  const gpuMemUsed = S['gpu-mem-used'] != null ? Number(S['gpu-mem-used']) : undefined;
  if (gpuMem != null && !(gpuMem > 0)) { process.stderr.write(`${red('--gpu-mem')} must be a positive number of GiB\n`); process.exit(2); }
  if (gpuMemUsed != null && !(gpuMemUsed >= 0)) { process.stderr.write(`${red('--gpu-mem-used')} must be a number of GiB, 0 or more\n`); process.exit(2); }
  if (S.gpu != null && !resolveServeGpu(S.gpu)) {
    process.stderr.write(`${red('unknown --gpu')} ${S.gpu}: give a card id or an unambiguous prefix (h100, h200, b200, a100-80g, a100-40g, a40, gh200-96g, gh200-144g, rtx-pro-6000, ascend-910b, l40s, l4, ...), or --gpu-mem <GiB> for any other card\n`);
    process.exit(2);
  }
  const gpus = S.gpus != null ? Number(S.gpus) : undefined;
  if (gpus != null && !(Number.isInteger(gpus) && gpus > 0)) { process.stderr.write(`${red('--gpus')} must be a positive integer\n`); process.exit(2); }
  let sampler;
  if (S.sampler) {
    const o = {};
    for (const part of String(S.sampler).split(',')) { const [k, v] = part.split('='); if (k && v != null) o[k.trim()] = v.trim(); }
    sampler = readSampler(o);
  }
  let receiptInputs = null;
  if (S.receipt) {
    const fs = await import('node:fs');
    const path = await import('node:path');
    if (parsed.engine !== 'vllm') { process.stderr.write(`${red('--receipt')} reads vLLM startup plans and logs; this launch is ${parsed.engine}\n`); process.exit(2); }
    let files;
    try {
      files = fs.statSync(S.receipt).isDirectory()
        ? fs.readdirSync(S.receipt).filter((f) => /^startup_plan_.*\.json$/.test(f)).sort().map((f) => path.join(S.receipt, f))
        : [S.receipt];
    } catch (e) { process.stderr.write(`${red('cannot read --receipt')} ${S.receipt}: ${e.message}\n`); process.exit(2); }
    if (!files.length) { process.stderr.write(`${red('--receipt')} ${S.receipt}: no startup_plan_*.json in the directory\n`); process.exit(2); }
    receiptInputs = files.map((f) => readReceiptInput(fs.readFileSync(f, 'utf8'), f));
  }
  const logVersion = receiptInputs?.find((x) => x.kind === 'startup-log' && x.vllmVersion)?.vllmVersion;
  const engineVersion = parsed.engine === 'vllm' ? (S['vllm-version'] ?? logVersion?.replace(/^(\d+\.\d+\.\d+).*$/, '$1')) : parsed.engine === 'sglang' ? S['sglang-version'] : undefined;
  const r = await serveCheckHFModel(ref, { engine: parsed.engine, args: parsed.args, gpu: S.gpu, gpus, sampler, against: S.against, engineVersion, gpuMemGiB: gpuMem, gpuMemUsedGiB: gpuMemUsed });
  if (r.error) { process.stderr.write(`${red('cannot read')} ${ref}: ${r.error}\n`); process.exit(2); }
  let receipt = null;
  if (receiptInputs) {
    const pred = predictionFromReport(r.report);
    receipt = pred ? buildReceipt(receiptInputs, pred) : { source: S.receipt, rows: [], notes: ['no prediction to compare against: the memory check needs --gpu and a config with layer geometry'], compared: false };
  }
  const blocked = r.report.findings.some((f) => f.severity === 'block');
  if (S.json) {
    process.stdout.write(JSON.stringify({ model: ref, command: Array.isArray(cmd) ? cmd.join(' ') : cmd, ignoredFlags: parsed.ignored, ...r.report, ...(receipt ? { receipt } : {}) }, null, 2) + '\n');
  } else {
    let text = renderServeText(r.report, r.name)
      .replace(/^ {2}block (.*)$/gm, (_, t) => `  ${red('block')} ${bold(t)}`)
      .replace(/^ {2}warn {2}(.*)$/gm, (_, t) => `  ${yellow('warn ')} ${t}`)
      .replace(/^ {2}info {2}(.*)$/gm, (_, t) => `  ${dim('info ')} ${t}`);
    if (parsed.ignored.length) text += `  ${dim(`flags not read by this check: ${parsed.ignored.join(' ')}`)}\n\n`;
    if (receipt) text += renderReceiptText(receipt);
    process.stdout.write(text);
  }
  process.exit(await finish({ command: 'serve-check', model: ref, serve: r.report, engine: parsed.engine, gpu: S.gpu, json: S.json }, blocked ? 1 : 0));
}

// ── rightsize: requested vs needed over a team's past jobs ──────────────────
//
// A subcommand rather than a flag, because its input is a CSV of jobs and not
// a model id. Everything it prints comes from `scripts/rightsize.ts` through
// the bundle; this block only reads files and writes the result.
if (args[0] === 'rightsize') {
  const rest = args.slice(1);
  const ropts = {};
  const rpos = [];
  for (let i = 0; i < rest.length; i++) {
    const a = rest[i];
    if (a === '--prices' || a === '--out') { ropts[a.slice(2)] = rest[++i]; continue; }
    const eq = /^--(prices|out)=(.*)$/.exec(a);
    if (eq) { ropts[eq[1]] = eq[2]; continue; }
    if (a === '--json') { ropts.json = true; continue; }
    if (a === '-h' || a === '--help') { ropts.help = true; continue; }
    rpos.push(a);
  }
  if (ropts.help || rpos.length !== 1) {
    process.stdout.write(`neurarch rightsize: requested vs needed GPU memory over past jobs

  npx neurarch rightsize <jobs.csv> [--prices prices.json] [--out report.md] [--json]

CSV header row, any column order:
  job_id, model (HF id or path to a .neurarch.json graph), gpu (T4, L4, A10G,
  A100-40, A100-80, L40S, H100, H200, or 8xH100), hours, and optionally gpus,
  batch (per device, default 32), seq_len, lora_rank, attention (sdpa | flash | eager).

--prices is a JSON object of card -> USD per GPU-hour; cards it omits keep the
default list price. Model configs are read from huggingface.co (set HF_TOKEN
for gated repos); nothing is uploaded.
`);
    process.exit(ropts.help ? 0 : 2);
  }
  const { readFile, writeFile } = await import('node:fs/promises');
  let csv;
  try { csv = await readFile(rpos[0], 'utf8'); } catch (e) {
    process.stderr.write(`${red('cannot read')} ${rpos[0]}: ${e.message}\n`);
    process.exit(2);
  }
  let priced = { cards: DEFAULT_CARDS, overridden: [] };
  if (ropts.prices) {
    let json;
    try { json = JSON.parse(await readFile(ropts.prices, 'utf8')); } catch (e) {
      process.stderr.write(`${red('cannot read')} --prices ${ropts.prices}: ${e.message}\n`);
      process.exit(2);
    }
    const p = applyPrices(json);
    if (p.error) { process.stderr.write(`${red('--prices')} ${p.error}\n`); process.exit(2); }
    priced = p;
  }
  const report = await rightsize(csv, { cards: priced.cards, overridden: priced.overridden });
  if (report.error) { process.stderr.write(`${red('cannot read')} ${rpos[0]}: ${report.error}\n`); process.exit(2); }
  const out = ropts.json ? JSON.stringify({ headline: headline(report), ...report }, null, 2) + '\n' : renderMarkdown(report);
  if (ropts.out) {
    await writeFile(ropts.out, out);
    process.stdout.write(`${headline(report)}\n${dim(`report written to ${ropts.out}`)}\n`);
  } else {
    process.stdout.write(out);
  }
  process.exit(0);
}

// `--data 3M` and `--gpu a100` take a value, so their value must not fall
// through to `positional` and be read as a second model id.
const VALUED = new Set(['--data', '--gpu', '--lora', '--quant', '--fit', '--serve', '--batch', '--attention', '--seq-len', '--gen', '--precision', '--tokenizer-size', '--classes', '--image-size', '--channels']);
const flags = new Set();
const opts = {};
const positional = [];
for (let i = 0; i < args.length; i++) {
  const a = args[i];
  if (VALUED.has(a)) { opts[a.slice(2)] = args[++i]; continue; }
  const eq = a.startsWith('--') && a.includes('=') ? a.slice(2).split('=') : null;
  if (eq && VALUED.has(`--${eq[0]}`)) { opts[eq[0]] = eq.slice(1).join('='); continue; }
  if (a.startsWith('-')) { flags.add(a); continue; }
  positional.push(a);
}

if (flags.has('-h') || flags.has('--help') || positional.length === 0) {
  process.stdout.write(`neurarch: the release gate for the models you run yourself

  Before a change goes live
  npx neurarch gate [paths] --gpu l4 --gpus 4 --record gate.json
                                     the three checks below as one verdict, one exit code and one record (--help)
  npx neurarch ledger export --since 2026-11-01 --audit-pack audit/
                                     the admission record as CSV, JSON or an audit pack (--help)
  npx neurarch ledger live           what is live: per repository and model, the newest run that let it through (--help)
  npx neurarch ledger outcome --guidellm benchmarks.json --ledger ledger.jsonl
                                     a GuideLLM report as what was measured, joined to the prediction for that launch (--help)
  npx neurarch status [paths]        where each model stands: pinned or not, what the change record holds since the pin or in 30 days
  npx neurarch scan [paths]          every model your code pulls: unpinned or changed remote code, pickle weights, upstream changes since your pin
  npx neurarch template-check <id>   the prompt vLLM or SGLang sends against the reference; --from <rev> for an upstream change
  npx neurarch serve-check <model-id> --gpu l4 --gpus 4 -- vllm serve <model-id> -tp 4 --max-model-len 32768
                                     will this vLLM / SGLang / llama.cpp launch start and hold what it promises (--help)
  npx neurarch pin-check [paths]     Hugging Face downloads not pinned to a commit (Bandit B615), --sarif
  npx neurarch watch [paths] --github-issue
                                     on a schedule: what changed upstream since each pin, one GitHub issue per model (--help)

  Sizing and diagnosis
  npx neurarch rightsize <jobs.csv>  requested vs needed GPU over your past jobs (--help for the CSV)
  npx neurarch layout <model-id> --tp 4 --pp 4 --dp 8 --global-batch 512 --seq-len 4096
                                     is this TP/PP/DP split legal, balanced, and worth running (--help)
  npx neurarch oom <error.txt> --model <id> --batch N
                                     why a job ran out of GPU memory, and the least invasive fix
  npx neurarch policy --help         the repo's .neurarch.yml: severities, budget lines, waivers, baseline, --sarif
  npx neurarch weights-diff <a> <b>  Which tensors differ between two local checkpoints, and the shape of each edit
  npx neurarch robot-check <hf-id | dir>  Do a LeRobot policy's files agree on how its actions are normalized

  npx neurarch <model-id>            e.g. Qwen/Qwen3-8B, bert-base-uncased
  npx neurarch <model-id> --json     machine-readable
  npx neurarch <model-id> --layers   every layer, not the first 12

  npx neurarch <model-id> --data 3M            what one training run would cost
  npx neurarch <model-id> --data 40M --gpu a100-80g ... on a particular card
  npx neurarch <model-id> --data 3M --batch 8 --attention eager
                                     ... with the training peak sized for that batch and kernel
  npx neurarch <model-id> --batch 8 --seq-len 8192
                                     the training peak alone, at that batch and sequence length
  npx neurarch <model-id> --inference --batch 4 --seq-len 4096 --gen 512 [--precision bf16]
                                     inference peak: weights plus KV cache at prompt + generated
                                     tokens, and which cards hold it (default batch ${DEFAULT_INFERENCE_BATCH}, ${DEFAULT_GEN_TOKENS} generated, bf16)
  npx neurarch <model-id> --lora r=16,targets=q_proj,v_proj --quant int8 --fit a100-40g
                                     the change record: what may move on this base, and whether the gate approves it
                                     (memory sized at batch 32 and ${DEFAULT_SEQ_LEN} tokens unless --batch / --seq-len say otherwise)
  npx neurarch <model-id> --lora-targets   every Linear a LoRA can target, and PEFT target_modules
                                     for the attention and all-linear presets with r=8 / r=16 totals
  npx neurarch <model-id> --seq-len 1024 --tokenizer-size 30524 --classes 5 [--image-size 384 --channels 1]
                                     does YOUR data fit what the config accepts: sequence vs the
                                     position table, tokenizer vs the embedding, labels vs the head,
                                     image size and channels vs the first layer. These crash on the
                                     first batch, after the reservation; this says so before it.

--data takes the size of YOUR training set (3M, 500k, 2B). Without it there is
no price, because a cost with no workload behind it is a cost for somebody
else's homework. --gpu is one of: ${PREFLIGHT_GPUS.map((g) => gpuId(g.name)).join(', ')}.
--attention is sdpa (default, Hugging Face's own), flash or eager; only eager
stores the attention score matrices, and the plan says what eager would add.
--seq-len is tokens per sample for a text model. Default ${DEFAULT_SEQ_LEN}, or the
model's context when shorter: max_position_embeddings is the longest input the
model accepts, not the length anyone trains at.

Prints the parameter count derived from config.json alone next to the count
the published checkpoint stores, so you can see whether the reconstruction is
worth anything before you trust the rest. A repo with no safetensors index has
no published count: the comparison is refused, but sizing flags (--batch,
--seq-len, --data, --lora, --attention, --inference) still size it from the
config and say there was nothing to compare.

Set HF_TOKEN to read a gated repo. Nothing is uploaded and nothing is stored.
`);
  process.exit(positional.length === 0 && !flags.has('-h') && !flags.has('--help') ? 2 : 0);
}

// The kernel and the batch the training peak is sized for. Read once, here,
// so the text path and --json cannot size the same run two ways. `--attention`
// goes through the plan's own reader: sdpa when absent, refused when unknown.
const attention = readAttention(opts.attention);
if (attention == null) {
  process.stderr.write(`\n  ${red('unknown --attention')} ${opts.attention}. One of: sdpa (default), flash, eager\n`);
  process.exit(2);
}
let batchSize;
if (opts.batch != null) {
  batchSize = Number(opts.batch);
  if (!Number.isInteger(batchSize) || batchSize < 1) {
    process.stderr.write(`\n  ${red('cannot read')} --batch ${opts.batch}. Use a positive integer.\n`);
    process.exit(2);
  }
}
// Same reader `/api/v1/plan` uses for `seq_len`: undefined means the default.
const seqLen = readSeqLen(opts['seq-len']);
if (seqLen === null) {
  process.stderr.write(`\n  ${red('cannot read')} --seq-len ${opts['seq-len']}. Use a positive integer.\n`);
  process.exit(2);
}
/** `--gpu` resolved, plus `--batch` when given; undefined when neither applies. */
const runFrom = (r) => {
  const base = r && !r.ambiguous ? r : undefined;
  return batchSize != null ? { ...(base ?? {}), batchSize } : base;
};

// `--inference`: the job is generation, not training. `--seq-len` is then the
// prompt, `--gen` the generated tokens, `--precision` the weights' dtype.
const inference = flags.has('--inference');
const precision = readInferencePrecision(opts.precision);
if (precision === null) {
  process.stderr.write(`\n  ${red('unknown --precision')} ${opts.precision}. One of: ${INFERENCE_PRECISIONS.join(', ')}\n`);
  process.exit(2);
}
let genTokens;
if (opts.gen != null) {
  genTokens = Number(opts.gen);
  if (!Number.isInteger(genTokens) || genTokens < 0) {
    process.stderr.write(`\n  ${red('cannot read')} --gen ${opts.gen}. Use a whole number of tokens.\n`);
    process.exit(2);
  }
}
const inferOpts = { batch: batchSize, promptTokens: seqLen, genTokens, precision };
/** The training-peak block runs on any of these; `--inference` replaces it. */
const trainingSizing = !inference && (opts.data != null || batchSize != null || seqLen != null || opts.attention != null);
// The data the caller describes. `--seq-len` is the same number the peak is
// sized at, so it is checked against the position scheme whenever it is given.
const DATA_FLAGS = [['seq-len', 'seqLen'], ['tokenizer-size', 'tokenizerSize'], ['classes', 'numClasses'], ['image-size', 'imageSize'], ['channels', 'channels']];
const dataSpec = {};
for (const [flag, key] of DATA_FLAGS) {
  if (opts[flag] == null) continue;
  const n = Number(opts[flag]);
  if (!Number.isInteger(n) || n < 1) {
    process.stderr.write(`\n  ${red('cannot read')} --${flag} ${opts[flag]}. Use a positive integer.\n`);
    process.exit(2);
  }
  dataSpec[key] = n;
}
const dataAsked = Object.keys(dataSpec).length > 0;
const sizingAsked = inference || trainingSizing || opts.lora != null || dataAsked;

const modelId = positional[0];
const result = await inspectHFModel(modelId);
// A repo with no safetensors index has no published count. The comparison is
// refused for that reason alone; a peak is arithmetic over config.json and
// does not need it, so a sizing question still gets an answer, with a line
// saying there was nothing to compare against.
const sizingOnly = !result.ok && result.sizing != null && sizingAsked;
const NO_COUNT_NOTE = 'no published parameter count to compare against (the repo has no safetensors index); sized from config.json alone';

if (flags.has('--json')) {
  const sizingFields = (f) => {
    const out = {};
    if (inference) out.inference = inferHFModel(f, inferOpts);
    // `cost.seqLen` is the tokens per sample the peak was sized at.
    if (trainingSizing) {
      out.cost = priceHFModel(
        f,
        opts.data != null && parseHumanSize(opts.data) ? { samples: parseHumanSize(opts.data), source: String(opts.data) } : undefined,
        runFrom(gpuFromFlag(opts.gpu)),
        undefined,
        attention,
        seqLen,
      ).plan.cost;
    }
    const spec = specFromFlags({ lora: opts.lora, quant: opts.quant, fit: opts.fit, serve: opts.serve });
    if (spec) out.change = priceHFModel(f, { samples: 50_000, source: 'assumed' }, runFrom(gpuFromFlag(opts.gpu)), spec, attention, seqLen).plan.change;
    if (flags.has('--lora-targets')) out.lora = priceHFModel(f, { samples: 50_000, source: 'assumed' }).plan.lora;
    if (dataAsked) out.dataFit = dataFitHFModel(f, dataSpec);
    return out;
  };
  const payload = result.ok
    ? {
        ok: true,
        modelId,
        compare: `https://neurarch.com/compare?a=${encodeURIComponent(modelId)}&b=&utm_source=${SOURCE}`,
        publishedParams: result.hub.publishedParams,
        derivedParams: result.facts.derivedParams,
        storedTwice: result.facts.storedTwice,
        ratio: result.facts.ratio,
        absDelta: result.facts.absDelta,
        tolerance: AGREE_TOLERANCE,
        agrees: result.facts.agrees,
        comparability: result.facts.comparability,
        caveat: result.facts.caveat,
        notModelled: result.facts.notModelled,
        layers: result.facts.layers,
        findings: result.facts.findings,
        ...sizingFields(result.facts),
      }
    : sizingOnly
      ? {
          ok: true,
          modelId,
          publishedParams: null,
          derivedParams: priceHFModel(result.sizing, undefined).plan.model.params,
          comparison: null,
          note: NO_COUNT_NOTE,
          ...sizingFields(result.sizing),
        }
      : { ok: false, modelId, reason: result.reason };
  process.stdout.write(JSON.stringify(payload, null, 2) + '\n');
  const code = payload.ok && !(payload.dataFit?.findings ?? []).some((f) => f.severity === 'block') ? 0 : 1;
  process.exit(!payload.ok ? code : await finish({ command: 'check', model: modelId, json: true, lint: payload.findings, dataFit: payload.dataFit, cost: payload.cost, inference: payload.inference, change: payload.change, params: payload.derivedParams, gpu: opts.gpu, dataGiven: opts.data != null }, code));
}

if (!result.ok && !sizingOnly) {
  process.stderr.write(`${red('cannot read')} ${bold(modelId)}\n  ${result.reason}\n`);
  process.exit(1);
}

const hub = result.hub;
const facts = result.ok ? result.facts : result.sizing;
/** Blocking findings; the exit code reads it. Empty when only sizing ran. */
const blockers = result.ok ? facts.findings.filter((f) => f.severity === 'block') : [];
/** What the policy layer reads at exit; each block below adds its report. */
const policyRun = { command: 'check', model: modelId, gpu: opts.gpu, dataGiven: opts.data != null, lint: result.ok ? facts.findings : undefined, params: result.ok ? facts.derivedParams : undefined };

process.stdout.write(`\n${bold(hub.modelId)}  ${dim(`${hub.modelType}${hub.pipelineTag ? ` · ${hub.pipelineTag}` : ''}`)}\n\n`);

if (sizingOnly) {
  const derived = priceHFModel(facts, undefined).plan.model.params;
  process.stdout.write(`  ${yellow('!')} ${NO_COUNT_NOTE}\n`);
  process.stdout.write(`  ${dim('derived (config.json alone) ')}  ${bold(humanParams(derived))}  ${dim(derived.toLocaleString())}\n`);
} else {
  const pct = (facts.ratio - 1) * 100;
  const sign = pct >= 0 ? '+' : '';

  // When the two counts are not measuring the same thing, say so before showing
  // them. The caveat is `scripts/model-pages.ts`'s wording verbatim (it says
  // "below"), so the page and the terminal cannot describe the same checkpoint
  // differently.
  if (facts.comparability !== 'comparable') {
    process.stdout.write(`  ${yellow('!')} ${facts.caveat}\n\n`);
  }
  // Mechanisms the config declares and the graph does not carry: printed
  // before the numbers, because they are why the two can disagree.
  for (const n of facts.notModelled ?? []) {
    process.stdout.write(`  ${yellow('!')} not modelled: ${n}\n`);
  }
  if ((facts.notModelled ?? []).length) process.stdout.write('\n');

  // The two numbers, first, because nothing below matters if they disagree.
  process.stdout.write(`  ${dim('published (safetensors.total)')}  ${bold(humanParams(hub.publishedParams))}  ${dim(hub.publishedParams.toLocaleString())}\n`);
  process.stdout.write(`  ${dim('derived (config.json alone) ')}  ${bold(humanParams(facts.derivedParams))}  ${dim(facts.derivedParams.toLocaleString())}\n`);
  // A tied matrix the file writes twice: read from the safetensors header,
  // and the delta below already counts it. Same sentence the /m/ page prints.
  if (facts.storedTwice) {
    process.stdout.write(`  ${dim('stored twice in the file    ')}  ${bold(`+${humanParams(facts.storedTwice.extra)}`)}  ${dim(facts.storedTwice.extra.toLocaleString())}\n`);
    process.stdout.write(`  ${yellow('!')} ${storedTwiceSentence(facts.storedTwice)}\n`);
  }

  const deltaLine = `${sign}${pct.toFixed(2)}%`;
  if (facts.comparability !== 'comparable') {
    process.stdout.write(`  ${dim('difference                  ')}  ${yellow(deltaLine)}  ${yellow(`not comparable (${facts.comparability})`)}\n`);
  } else if (facts.agrees) {
    process.stdout.write(`  ${dim('difference                  ')}  ${green(deltaLine)}  ${green(`within ${(AGREE_TOLERANCE * 100).toFixed(0)}%: the reconstruction matches the checkpoint`)}\n`);
  } else {
    process.stdout.write(`  ${dim('difference                  ')}  ${yellow(deltaLine)}  ${yellow(`outside ${(AGREE_TOLERANCE * 100).toFixed(0)}%: read the layer table before trusting it`)}\n`);
  }

  const layers = facts.layers;
  const shown = flags.has('--layers') ? layers : layers.slice(0, 12);
  process.stdout.write(`\n  ${bold('layers')} ${dim(`(${layers.length}${shown.length < layers.length ? `, showing ${shown.length}; --layers for all` : ''})`)}\n`);
  const w = Math.max(...shown.map((l) => l.name.length), 4);
  for (const l of shown) {
    process.stdout.write(`    ${dim(String(l.index).padStart(3))}  ${l.name.padEnd(w)}  ${dim(l.typeLabel.padEnd(20))}  ${l.outShape}\n`);
  }

  const warns = facts.findings.filter((f) => f.severity === 'warn');
  process.stdout.write(`\n  ${bold('checks')}  `);
  if (blockers.length) {
    process.stdout.write(`${red(`${blockers.length} blocking`)}${warns.length ? `, ${yellow(`${warns.length} warning`)}` : ''}\n`);
    for (const f of blockers.slice(0, 5)) process.stdout.write(`    ${red('block')} ${f.rule}: ${f.message}\n`);
  } else if (warns.length) {
    process.stdout.write(`${yellow(`${warns.length} warning`)}\n`);
    for (const f of warns.slice(0, 5)) process.stdout.write(`    ${yellow('warn')}  ${f.rule}: ${f.message}\n`);
  } else {
    process.stdout.write(`${green('clean')}\n`);
  }
}

// ── Does the data fit what the config accepts ───────────────────────────────
//
// Before memory, because a job that indexes past a table on its first batch
// does not get far enough for its peak to matter.
if (dataAsked) {
  const fit = dataFitHFModel(facts, dataSpec);
  policyRun.dataFit = fit;
  const blocks = fit.findings.filter((f) => f.severity === 'block');
  process.stdout.write(`\n  ${bold('data fit')} ${dim(`checked: ${fit.checked.join(', ') || 'nothing'}`)}\n`);
  if (!fit.findings.length && fit.checked.length) process.stdout.write(`    ${green('fits')}  ${dim('every stated field is within what the config accepts')}\n`);
  for (const f of fit.findings) {
    process.stdout.write(`    ${f.severity === 'block' ? red('block') : yellow('warn ')} ${f.title}\n`);
    process.stdout.write(`          ${dim(f.detail)}\n`);
    process.stdout.write(`          ${dim(`fix: ${f.fix}`)}\n`);
  }
  for (const s of fit.skipped) process.stdout.write(`    ${dim(`not checked: ${s.check} (${s.reason})`)}\n`);
  for (const b of blocks) blockers.push({ title: b.title });
}

// ── What an inference job needs ────────────────────────────────────────────
//
// Weights at the stated precision plus the KV cache at the last generated
// token, the same 1.15x headroom as the training check. No activation term,
// and the lines below say what that leaves out.
if (inference) {
  const ip = inferHFModel(facts, inferOpts);
  policyRun.inference = ip;
  if (!ip) {
    process.stderr.write(`\n  ${red('cannot size')} inference for ${modelId}: no weights read from the config\n`);
    process.exit(1);
  }
  // The words carry the answer and the colour only repeats it: piped into a
  // file or a CI log (NO_COLOR, no TTY) a bare card name read as "fits" for every card.
  const fits = ip.fits.map((g) => (g.fits ? green(`${gpuSlug(g.gpu)} yes`) : red(`${gpuSlug(g.gpu)} no`))).join('  ');
  process.stdout.write(`\n  ${bold('inference memory')} ${dim(`batch ${ip.batch}, ${ip.promptTokens} prompt + ${ip.genTokens} generated tokens, ${ip.precision} weights`)}\n`);
  process.stdout.write(`    ${dim('weights       ')}  ${ip.weightsGb.toFixed(1)} GB\n`);
  process.stdout.write(`    ${dim('KV cache      ')}  ${ip.kvGb.toFixed(1)} GB ${dim(`(${(ip.kvBytesPerToken / 1024).toFixed(0)} KiB per token x ${ip.promptTokens + ip.genTokens} tokens x batch ${ip.batch})`)}\n`);
  // Mamba / DeltaNet layers hold a fixed state per sequence instead of a
  // per-token cache; printed only when the model has such layers.
  if (ip.stateBytesPerSequence > 0) {
    process.stdout.write(`    ${dim('recurrent st. ')}  ${ip.stateGb.toFixed(2)} GB ${dim(`(${(ip.stateBytesPerSequence / 1e6).toFixed(1)} MB per sequence x batch ${ip.batch}, fixed whatever the context)`)}\n`);
  }
  process.stdout.write(`    ${dim('peak          ')}  ${bold(`${ip.peakGb.toFixed(1)} GB`)} ${dim(`(${(ip.peakGb * ip.headroom).toFixed(1)} GB with ${ip.headroom}x headroom)`)}\n`);
  process.stdout.write(`    ${dim('fits          ')}  ${fits}\n`);
  if (seqLen == null) process.stdout.write(`    ${dim('tokens        ')}  ${dim(`${ip.promptTokens} prompt tokens assumed; --seq-len to set the prompt, --gen the generated tokens`)}\n`);
  process.stdout.write(`    ${dim(`not counted: ${ip.notCounted.join('; ')}`)}\n`);
}

// ── What one run would cost, and what it needs ─────────────────────────────
//
// The price only with a workload. A price printed by default would be a price
// over 50,000 assumed rows, which is nobody's training set, and it would be the
// largest number on the screen: the one thing a reader takes away would be the
// one thing nobody stated. The memory needs no workload, so `--batch`,
// `--seq-len` or `--attention` alone print the peak without a price.
if (trainingSizing) {
  let samples = null;
  if (opts.data != null) {
    samples = parseHumanSize(opts.data);
    if (samples == null || samples <= 0) {
      process.stderr.write(`\n  ${red('cannot read')} --data ${opts.data}. Use a count like 3M, 500k, 2B, or 1200000.\n`);
      process.exit(2);
    }
  }
  // The card has to reach the estimate, not just the argument list. An
  // accepted `--gpu` that still priced on the default would be the worst kind
  // of flag: the output looks like an answer to what was asked.
  const run = gpuFromFlag(opts.gpu);
  if (run === null) {
    process.stderr.write(`\n  ${red('unknown --gpu')} ${opts.gpu}. One of: ${PREFLIGHT_GPUS.map((g) => gpuId(g.name)).join(', ')}\n`);
    process.exit(2);
  }
  if (run && run.ambiguous) {
    process.stderr.write(`\n  ${red('--gpu')} ${opts.gpu} matches ${run.ambiguous.join(' and ')}. Say which one.\n`);
    process.exit(2);
  }
  const { plan } = priceHFModel(facts, samples != null ? { samples, source: String(opts.data) } : undefined, runFrom(run), undefined, attention, seqLen);
  const cost = plan.cost;
  policyRun.cost = cost;
  if (samples != null) {
    const hrs = cost.estTrainSec != null ? cost.estTrainSec / 3600 : null;
    const money = cost.estCostUsd == null ? 'n/a'
      : cost.estCostUsd < 1 ? `$${cost.estCostUsd.toFixed(2)}`
      : cost.estCostUsd < 1000 ? `$${cost.estCostUsd.toFixed(0)}`
      : `$${Math.round(cost.estCostUsd).toLocaleString('en-US')}`;
    const time = hrs == null ? 'n/a' : hrs >= 24 ? `${(hrs / 24).toFixed(1)} days` : `${hrs.toFixed(1)} h`;
    process.stdout.write(`\n  ${bold('one training run')} ${dim(`over ${samples.toLocaleString()} samples`)}\n`);
    process.stdout.write(`    ${dim('quoted        ')}  ${bold(money)}  ${dim(`on ${cost.fitsGpu ?? 'a GPU'}, ${time}`)}\n`);
  } else {
    process.stdout.write(`\n  ${bold('training memory')} ${dim('(no price without --data)')}\n`);
  }
  // Three answers per card: green fits on the conservative peak, yellow
  // borderline (the estimate fits, the conservative peak does not: measure
  // once), red does not fit. An older engine without `gpuVerdict` falls back
  // to the point-estimate boolean.
  const fits = Object.entries(cost.gpuVerdict ?? cost.gpuFits)
    .map(([card, v]) => (v === null ? dim(`${card} n/a`) : v === 'fits' || v === true ? green(`${card} yes`) : v === 'borderline' ? yellow(`${card} borderline`) : red(`${card} no`)))
    .join('  ');
  const batchShown = /at batch (\d+)/.exec(cost.assumptions)?.[1] ?? '32';
  // The sequence length is printed because it moves the peak more than the
  // batch does: a config's context window is not a training length.
  const tokens = cost.seqLen != null ? `, ${cost.seqLen} tokens` : '';
  process.stdout.write(`    ${dim('fits          ')}  ${fits}  ${dim(`(${opts.lora != null ? 'full fine-tune ' : ''}training peak ~${cost.peakGb.toFixed(1)} GB at batch ${batchShown}${tokens}${cost.activationGb == null ? ', activations unknown' : ''}, 1.15x headroom)`)}\n`);
  if (cost.peakGbUpper > 0) {
    const u = cost.upperBound;
    process.stdout.write(`    ${dim('upper bound   ')}  ${cost.peakGbUpper.toFixed(1)} GB ${dim(`(the estimate x ${u.multiplier}: held out by architecture, ${Math.round(u.coverage * 100)}% of ${u.runs} measured runs peaked at or under it)`)}\n`);
    if (Object.values(cost.gpuVerdict ?? {}).includes('borderline')) {
      process.stdout.write(`    ${dim('borderline    ')}  ${yellow('the estimate fits, the upper bound with 1.15x headroom does not: measure once (one step at this batch) before reserving')}\n`);
    }
    const mbs = cost.maxBatchSafe;
    if (mbs && (mbs.T4 != null || mbs.A100_40 != null || mbs.H100_80 != null)) {
      const v = (x) => (x == null ? 'n/a' : x.toLocaleString('en-US'));
      process.stdout.write(`    ${dim('safe batch    ')}  T4 ${v(mbs.T4)}  A100_40 ${v(mbs.A100_40)}  H100_80 ${v(mbs.H100_80)} ${dim('(largest batch the upper bound fits)')}\n`);
    }
  }
  if (cost.shareable) {
    const sh = cost.shareable;
    const pick = sh.cards.filter((c) => ['T4 (16GB)', 'A100 (40GB)', 'H100 (80GB)'].includes(c.gpu)).map((c) => `${c.copies} on ${gpuSlug(c.gpu)}`).join(', ');
    const mig = [['A100-40', sh.mig.A100_40], ['A100-80', sh.mig.A100_80], ['H100', sh.mig.H100_80]].filter(([, p]) => p).map(([g, p]) => `${g} ${p}`).join(', ');
    const anyCopy = sh.cards.some((c) => c.copies > 0);
    process.stdout.write(`    ${dim('shareable     ')}  ${anyCopy ? pick : 'no listed card holds one copy'}${mig ? `; smallest MIG slice ${mig}` : ''} ${dim(`(${sh.perCopyGb.toFixed(1)} GB a copy; memory only, compute and bandwidth not considered)`)}\n`);
  }
  if (opts.lora != null) process.stdout.write(`    ${dim('adapter       ')}  ${dim('the change record below sizes the LoRA run: frozen bf16 base, adapters with AdamW state, the same activations')}\n`);
  if (cost.seqLen != null && seqLen == null) {
    process.stdout.write(`    ${dim('tokens        ')}  ${dim(`${cost.seqLen} assumed (default ${DEFAULT_SEQ_LEN}, or the context if shorter); --seq-len to change`)}\n`);
  }
  const att = attentionPhrase(cost.attention, cost.attentionScoresGb);
  if (att) process.stdout.write(`    ${dim('attention     ')}  ${att.slice('attention: '.length)}\n`);
  process.stdout.write(`    ${dim('derived, not measured: nothing here was trained')}\n`);
}

// ── The change record ───────────────────────────────────────────────────────
//
// `--lora`, `--quant`, `--fit`, `--serve` describe an intent on top of this
// base: what is allowed to move, at what precision, on which card. The plan
// reads it with the same arithmetic as the price above and either approves it
// or names the line it refuses. Nothing here says whether the adapter will
// train well; the gate is memory, fit and policy, and it says so.
const spec = specFromFlags({ lora: opts.lora, quant: opts.quant, fit: opts.fit, serve: opts.serve });
if (spec) {
  const samples = opts.data != null ? parseHumanSize(opts.data) : null;
  const run = gpuFromFlag(opts.gpu);
  const { plan } = priceHFModel(facts, { samples: samples && samples > 0 ? samples : 50_000, source: opts.data != null ? String(opts.data) : 'assumed' }, runFrom(run), spec, attention, seqLen);
  const ch = plan.change;
  policyRun.change = ch;
  if (ch) {
    const gateOk = ch.gate.ok;
    process.stdout.write(`\n  ${bold('change record')} ${dim(`spec ${ch.specId} on ${ch.baseFingerprint}`)}\n`);
    const desc = [];
    if (ch.spec.adapter) desc.push(`${String(ch.spec.adapter.peft).toUpperCase()} r=${ch.spec.adapter.rank}${ch.spec.adapter.targets.length ? ` on ${ch.spec.adapter.targets.join(',')}` : ''}`); else desc.push('full weights');
    if (ch.spec.quant) desc.push(ch.spec.quant.precision);
    if (ch.spec.serving) desc.push(`serve ${ch.spec.serving.gpu}`);
    if (ch.spec.constraints.must_fit) desc.push(`fit ${ch.spec.constraints.must_fit}`);
    process.stdout.write(`    ${dim('allowed to move')}  ${desc.join(' · ')}\n`);
    const e = ch.estimates;
    if (e.trainMemGb != null) process.stdout.write(`    ${dim('train memory   ')}  ${(e.trainMemGb * CHANGE_HEADROOM).toFixed(1)} GB ${dim(ch.spec.adapter ? `(peak ${e.trainMemGb.toFixed(1)} GB, ${humanParams(e.trainableParams)} trainable, ${CHANGE_HEADROOM}x headroom)` : `(peak ${e.trainMemGb.toFixed(1)} GB, full weights, ${CHANGE_HEADROOM}x headroom)`)}\n`);
    // The peak is only true at a workload: say which, and that it was assumed when the caller gave none.
    if (e.trainMemGb != null) {
      const assumed = [batchSize == null ? '--batch' : null, seqLen == null && e.seqLen != null ? '--seq-len' : null].filter(Boolean);
      process.stdout.write(`    ${dim('sized at       ')}  batch ${e.batchSize}${e.seqLen != null ? `, ${e.seqLen} tokens per sample` : ''}${assumed.length ? dim(` (assumed; ${assumed.join(', ')} to change)`) : ''}\n`);
    }
    if (e.weightBytes != null) process.stdout.write(`    ${dim('weights        ')}  ${(e.weightBytes / 1e9).toFixed(2)} GB ${dim(`at ${ch.spec.quant ? ch.spec.quant.precision : 'fp16'}`)}\n`);
    if (e.servingFits != null) process.stdout.write(`    ${dim('serving        ')}  ${e.servingFits ? green('fits') : red('does not fit')}\n`);
    process.stdout.write(`    ${dim('gate           ')}  ${gateOk ? green('approved') : red(`refused (${ch.gate.blockers.length} blocker${ch.gate.blockers.length === 1 ? '' : 's'})`)}\n`);
    for (const b of ch.gate.blockers) process.stdout.write(`      ${red('!')} ${b.title}\n`);
    for (const w of ch.gate.warnings) process.stdout.write(`      ${dim('-')} ${w.title}\n`);
    process.stdout.write(`    ${dim('the gate is memory, fit and policy; it does not say whether the adapter trains well')}\n`);
    if (!gateOk) blockers.push({ title: ch.gate.blockers[0].title });
  }
}

// ── LoRA targets ────────────────────────────────────────────────────────────
//
// Behind a flag because the default screen is the parameter check and the
// change record is memory first. Every number is r x (in + out) over the
// reconstructed Linear layers; nothing here says which preset trains better.
if (flags.has('--lora-targets')) {
  const { plan } = priceHFModel(facts, { samples: 50_000, source: 'assumed' });
  if (plan.lora) {
    process.stdout.write('\n');
    for (const line of renderLoraText(plan.lora).split('\n')) process.stdout.write(`  ${line}\n`);
  }
}

// `/m/<key>` exists only for the checkpoints already published there, so ask
// rather than hand out a 404. A failed or slow lookup simply prints nothing.
let publishedPage = null;
try {
  const idx = await fetch('https://neurarch.com/m/index.json', { signal: AbortSignal.timeout(3000) });
  if (idx.ok) {
    const key = keyFor(modelId);
    const listed = (await idx.json())?.models?.some((m) => m.key === key);
    if (listed) publishedPage = `https://neurarch.com/m/${key}.html?utm_source=${SOURCE}`;
  }
} catch { /* no page line */ }

process.stdout.write('\n');
if (publishedPage) process.stdout.write(`  ${dim(`page     ${publishedPage}`)}\n`);
process.stdout.write(`  ${dim(`compare  https://neurarch.com/compare?a=${encodeURIComponent(modelId)}&b=&utm_source=${SOURCE}`)}\n`);
process.stdout.write(`  ${dim('check    POST https://www.neurarch.com/api/v1/check')}\n\n`);
process.exit(await finish(policyRun, blockers.length ? 1 : 0));
