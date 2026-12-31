/**
 * `neurarch template-check <hf-id>`: does the prompt an engine sends match the
 * lab's reference, and did an upstream template change move it?
 *
 * Reads chat_template.jinja (or tokenizer_config.json's chat_template) at the
 * given revisions from the Hugging Face Hub, then renders a fixed conversation
 * set with src/utils/templateConformance.ts (through engine.bundle.mjs). No
 * weights, no GPU. Exit 1 when a prompt differs, so it can gate CI.
 */
import { createHash } from 'node:crypto';

const tty = process.stdout.isTTY && !process.env.NO_COLOR;
const c = (code, s) => (tty ? `\x1b[${code}m${s}\x1b[0m` : String(s));

const HELP = `neurarch template-check: the prompt an engine sends, against the reference

  npx neurarch template-check <hf-id> [--at <rev>] [--tool-parts] [--json]
  npx neurarch template-check <hf-id> --from <rev> [--to <rev>] [--tool-parts] [--json]

With one revision (--at, default main): renders the model's chat template the
way transformers' apply_chat_template is usually called (content as a string)
and the way vLLM calls it with --chat-template-content-format auto (system,
user and assistant content as text parts when the template reads parts; tool
results as strings, as measured on vLLM 0.33.0), on a system+user turn, a
multi-turn chat and a tool call. A difference is a prompt vLLM sends that the
reference does not. --tool-parts also hands tool results as parts, as older
stacks did and as a client that sends parts gets.

With --from: renders the template at both revisions in the engine's form. A
difference is an upstream change that moves what a deployment sends.

Set HF_TOKEN for gated repos. Exits 1 when any prompt differs, 2 on a read error.
`;

function templateFrom(tok) {
  const t = tok?.chat_template;
  if (typeof t === 'string') return t;
  if (Array.isArray(t)) {
    const d = t.find((x) => x && x.name === 'default') ?? t[0];
    return typeof d?.template === 'string' ? d.template : null;
  }
  return null;
}
const tokenText = (v) => (v && typeof v === 'object' && typeof v.content === 'string' ? v.content : typeof v === 'string' ? v : null);

async function readAt(id, rev) {
  const headers = process.env.HF_TOKEN ? { Authorization: `Bearer ${process.env.HF_TOKEN}` } : {};
  const get = async (file) => {
    const r = await fetch(`https://huggingface.co/${id}/resolve/${encodeURIComponent(rev)}/${file}`, { headers, signal: AbortSignal.timeout(20_000) });
    if (r.status === 404) return null;
    if (!r.ok) throw new Error(`${file} at ${rev}: HTTP ${r.status}${r.status === 401 || r.status === 403 ? ' (gated: set HF_TOKEN)' : ''}`);
    return r.text();
  };
  const [jinja, tokRaw] = await Promise.all([get('chat_template.jinja'), get('tokenizer_config.json')]);
  let tok = null;
  try { tok = tokRaw ? JSON.parse(tokRaw) : null; } catch { tok = null; }
  const text = jinja ?? templateFrom(tok);
  if (text == null) throw new Error(`no chat template at ${rev} (neither chat_template.jinja nor tokenizer_config.json carries one)`);
  return { text, specials: { bos_token: tokenText(tok?.bos_token), eos_token: tokenText(tok?.eos_token) } };
}

export async function templateCheckCommand(argv, lib) {
  const o = { engine: 'vllm', json: false };
  const pos = [];
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '-h' || a === '--help') { process.stdout.write(HELP); return 0; }
    if (a === '--json') { o.json = true; continue; }
    if (a === '--tool-parts') { o.toolParts = true; continue; }
    if (['--engine', '--at', '--from', '--to'].includes(a)) { o[a.slice(2)] = argv[++i]; continue; }
    if (a.startsWith('--')) { process.stderr.write(`unknown flag ${a}\n${HELP}`); return 2; }
    pos.push(a);
  }
  const id = pos[0];
  if (!id) { process.stderr.write(HELP); return 2; }
  if (!['vllm', 'sglang'].includes(o.engine)) { process.stderr.write(`--engine must be vllm or sglang\n`); return 2; }
  try {
    let result, labels, identity = {};
    if (o.from) {
      const to = o.to ?? 'main';
      const [a, b] = await Promise.all([readAt(id, o.from), readAt(id, to)]);
      result = lib.checkRevision(a.text, b.text, o.engine, a.specials, b.specials, { toolParts: !!o.toolParts });
      labels = { left: o.from.slice(0, 12), right: to.slice(0, 12) };
    } else {
      const at = o.at ?? 'main';
      const s = await readAt(id, at);
      result = lib.checkParity(s.text, o.engine, s.specials, { toolParts: !!o.toolParts });
      labels = { left: 'reference', right: o.engine };
      // Which template this verdict is about: the revision asked for and the bytes that were read there.
      identity = { at, templateSha256: createHash('sha256').update(s.text).digest('hex') };
    }
    if (o.json) process.stdout.write(JSON.stringify({ model: id, ...identity, ...result }, null, 2) + '\n');
    else {
      const text = lib.renderConformanceText(result, labels);
      process.stdout.write((result.verdict === 'different' ? c('31', text.split('\n')[0]) + '\n' + text.split('\n').slice(1).join('\n') : text) + '\n');
    }
    return result.verdict === 'different' ? 1 : 0;
  } catch (e) {
    process.stderr.write(`${c('31', 'cannot read the template')}: ${e.message}\n`);
    return 2;
  }
}
