/**
 * Template conformance: does the prompt an engine sends match the prompt the
 * reference sends, and did an upstream template change move it?
 *
 * Two comparisons, both on the same small fixed conversation set:
 *
 *  - `parity`: one template, rendered the way transformers' apply_chat_template
 *    is usually called (message content as a string) and the way vLLM calls it
 *    (with `--chat-template-content-format auto`, the default: system, user and
 *    assistant content as a list of `{type: 'text'}` parts whenever the
 *    template reads parts; tool results stay strings). A difference is a
 *    prompt the engine sends that the lab's reference does not.
 *
 *    How vLLM handles tool results was measured, not assumed: on 2026-11-13,
 *    vLLM 0.33.0's own parse_chat_messages kept a string tool result a string
 *    under the `openai` format. Earlier stacks passed tool results as parts
 *    (Z.ai's GLM-5.1 notice, 2026-04-16), and a client may send parts itself;
 *    `toolParts: true` renders that case.
 *  - `revision`: two templates (two commits of one repo), each rendered in the
 *    form the chosen engine uses. A difference is an upstream change that moves
 *    what a deployment sends without anyone touching the deployment.
 *
 * What it reports per conversation: same, different (with the first point the
 * texts diverge and a short excerpt of each side), or not comparable (the
 * renderer could not run a side). Never the full prompt.
 *
 * Renderer: @huggingface/jinja, the one transformers.js uses. It is not Python
 * Jinja2, so a template using a feature it lacks is `unrendered`, never `same`.
 * `same` is a statement about these conversations, not a proof of equivalence.
 *
 * PURE: no network, no store.
 */
import { Template } from '@huggingface/jinja';

export const CONFORMANCE_RENDERER = '@huggingface/jinja@0.5.10';

export type ContentForm = 'string' | 'parts';
export type ConformanceEngine = 'reference' | 'vllm' | 'sglang';

type Msg = Record<string, unknown>;
interface Case { name: string; messages: Msg[]; tools: unknown[] | null }

const TOOL = {
  type: 'function',
  function: { name: 'get_weather', description: 'Current weather for a city.', parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] } },
};

/** The fixed set, written in string form; the parts form is derived from it. */
export const CONFORMANCE_CASES: Case[] = [
  { name: 'system+user', messages: [{ role: 'system', content: 'You are a concise assistant.' }, { role: 'user', content: 'What is the capital of France?' }], tools: null },
  { name: 'multi-turn', messages: [{ role: 'user', content: 'Name a prime number.' }, { role: 'assistant', content: 'Seven.' }, { role: 'user', content: 'Another one, larger.' }], tools: null },
  {
    name: 'tool-call',
    messages: [
      { role: 'user', content: 'What is the weather in Paris?' },
      { role: 'assistant', content: '', tool_calls: [{ id: 'call_0', type: 'function', function: { name: 'get_weather', arguments: { city: 'Paris' } } }] },
      { role: 'tool', tool_call_id: 'call_0', name: 'get_weather', content: '{"temp_c": 18}' },
    ],
    tools: [TOOL],
  },
];

export interface PartsOptions { /** Also hand tool results as parts (older stacks, or a client that sends parts). Default false, as vLLM 0.33.0 does. */ toolParts?: boolean }

/** String content becomes one text part, as vLLM does under the `openai` content format; tool results stay strings unless `toolParts`. Empty strings stay empty strings. */
export function toParts(messages: Msg[], opts: PartsOptions = {}): Msg[] {
  return messages.map((m) => (typeof m.content === 'string' && m.content.length && (m.role !== 'tool' || opts.toolParts) ? { ...m, content: [{ type: 'text', text: m.content }] } : { ...m }));
}

export interface Specials { bos_token?: string | null; eos_token?: string | null }

type Rendered = { ok: true; text: string } | { ok: false; error: string };

function render(t: Template, c: Case, form: ContentForm, specials: Specials, opts: PartsOptions = {}): Rendered {
  try {
    const text = t.render({
      messages: structuredClone(form === 'parts' ? toParts(c.messages, opts) : c.messages),
      tools: c.tools ? structuredClone(c.tools) : null,
      documents: null,
      add_generation_prompt: true,
      bos_token: specials.bos_token ?? '',
      eos_token: specials.eos_token ?? '',
      date_string: '13 Nov 2026',
    });
    return { ok: true, text };
  } catch (e) {
    return { ok: false, error: String((e as Error).message ?? e).slice(0, 160) };
  }
}

function parse(text: string): Template | null {
  try { return new Template(text); } catch { return null; }
}

/**
 * The content form an engine hands this template. vLLM's `auto` detection
 * passes parts when the template iterates message content; we read that off
 * the rendering: a template that prints the user's text from a parts list
 * reads parts. The reference (transformers, called with string content) is
 * always `string`.
 */
export function engineForm(templateText: string, engine: ConformanceEngine): ContentForm {
  if (engine === 'reference') return 'string';
  const t = parse(templateText);
  if (!t) return 'string';
  const probe = render(t, { name: 'probe', messages: [{ role: 'user', content: 'neurarch-probe-text' }], tools: null }, 'parts', {});
  // A template that prints the content variable whole stringifies the list,
  // so the text shows up inside its JSON; that template does not read parts.
  return probe.ok && probe.text.includes('neurarch-probe-text') && !/"type"\s*:\s*"text"|'type'\s*:\s*'text'/.test(probe.text) ? 'parts' : 'string';
}

export type CaseVerdict =
  | { case: string; status: 'same' }
  | { case: string; status: 'different'; at: number; left: string; right: string }
  | { case: string; status: 'unrendered'; side: 'left' | 'right' | 'both'; error: string };

export interface ConformanceResult {
  kind: 'parity' | 'revision';
  engine: ConformanceEngine;
  /** What each side was rendered as. */
  leftForm: ContentForm;
  rightForm: ContentForm;
  verdict: 'same' | 'different' | 'unrendered';
  cases: CaseVerdict[];
  renderer: string;
}

const EXCERPT = 60;
function excerpt(s: string, at: number): string {
  const from = Math.max(0, at - 20);
  return JSON.stringify(s.slice(from, from + EXCERPT));
}

function compareCase(name: string, a: Rendered, b: Rendered): CaseVerdict {
  if (!a.ok || !b.ok) {
    const side = !a.ok && !b.ok ? 'both' : !a.ok ? 'left' : 'right';
    return { case: name, status: 'unrendered', side, error: (!a.ok ? a.error : (b as { error: string }).error) };
  }
  if (a.text === b.text) return { case: name, status: 'same' };
  let i = 0;
  while (i < a.text.length && i < b.text.length && a.text[i] === b.text[i]) i++;
  return { case: name, status: 'different', at: i, left: excerpt(a.text, i), right: excerpt(b.text, i) };
}

function summarise(cases: CaseVerdict[]): ConformanceResult['verdict'] {
  if (cases.some((c) => c.status === 'different')) return 'different';
  if (cases.every((c) => c.status === 'same')) return 'same';
  return 'unrendered';
}

/** One template: the reference prompt against the prompt `engine` sends. */
export function checkParity(templateText: string, engine: Exclude<ConformanceEngine, 'reference'>, specials: Specials = {}, opts: PartsOptions = {}): ConformanceResult {
  const t = parse(templateText);
  const rightForm = engineForm(templateText, engine);
  const cases: CaseVerdict[] = CONFORMANCE_CASES.map((c) => (t ? compareCase(c.name, render(t, c, 'string', specials), render(t, c, rightForm, specials, opts)) : { case: c.name, status: 'unrendered', side: 'both', error: 'the renderer could not parse the template' }));
  return { kind: 'parity', engine, leftForm: 'string', rightForm, verdict: summarise(cases), cases, renderer: CONFORMANCE_RENDERER };
}

/**
 * Each fixed conversation rendered as the reference renders it and as `engine` would, the texts
 * themselves (null where rendering failed). For an archive that stores what a prompt was, not only
 * whether two prompts agreed.
 */
export function renderCases(templateText: string, engine: Exclude<ConformanceEngine, 'reference'>, specials: Specials = {}, opts: PartsOptions = {}): { form: ContentForm; cases: { case: string; reference: string | null; engine: string | null }[] } {
  const t = parse(templateText);
  const form = engineForm(templateText, engine);
  const text = (r: Rendered | null) => (r && r.ok ? r.text : null);
  return {
    form,
    cases: CONFORMANCE_CASES.map((c) => ({ case: c.name, reference: t ? text(render(t, c, 'string', specials)) : null, engine: t ? text(render(t, c, form, specials, opts)) : null })),
  };
}

/** Two templates (two commits), each rendered in the form `engine` hands it. */
export function checkRevision(beforeText: string, afterText: string, engine: ConformanceEngine, specialsBefore: Specials = {}, specialsAfter: Specials = specialsBefore, opts: PartsOptions = {}): ConformanceResult {
  const a = parse(beforeText), b = parse(afterText);
  const leftForm = engineForm(beforeText, engine), rightForm = engineForm(afterText, engine);
  const cases: CaseVerdict[] = CONFORMANCE_CASES.map((c) => {
    if (!a || !b) return { case: c.name, status: 'unrendered', side: !a && !b ? 'both' : !a ? 'left' : 'right', error: 'the renderer could not parse the template' };
    return compareCase(c.name, render(a, c, leftForm, specialsBefore, opts), render(b, c, rightForm, specialsAfter, opts));
  });
  return { kind: 'revision', engine, leftForm, rightForm, verdict: summarise(cases), cases, renderer: CONFORMANCE_RENDERER };
}

/** Plain-text report for the CLI. */
export function renderConformanceText(r: ConformanceResult, labels: { left: string; right: string }): string {
  const lines: string[] = [];
  const head = r.verdict === 'same' ? 'same prompt' : r.verdict === 'different' ? 'DIFFERENT prompt' : 'not comparable';
  lines.push(`${head}: ${labels.left} (${r.leftForm} content) vs ${labels.right} (${r.rightForm} content), rendered with ${r.renderer}`);
  for (const c of r.cases) {
    if (c.status === 'same') lines.push(`  same        ${c.case}`);
    else if (c.status === 'different') lines.push(`  different   ${c.case} at char ${c.at}\n              ${labels.left}: ${c.left}\n              ${labels.right}: ${c.right}`);
    else lines.push(`  unrendered  ${c.case} (${c.side}): ${c.error}`);
  }
  if (r.verdict === 'same') lines.push('Same on these conversations; not a proof the templates agree on every input.');
  return lines.join('\n');
}
