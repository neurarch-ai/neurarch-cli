/**
 * Does a chat template call something it never defines?
 *
 * The failure this catches ships in real templates and only shows up on one
 * branch. LM Studio's bundled Gemma 4 template called `format_type_argument`
 * everywhere and never defined it, so plain chat worked and every request
 * that carried `tools[]` died with "Cannot call something that is not a
 * function" (lmstudio-ai/lmstudio-bug-tracker#2012). Python Jinja2 fails the
 * same way, as an UndefinedError, the first time the call runs. The GUI and a
 * chat-only smoke test both pass, which is why it reached users.
 *
 * Two passes, both static, no model and no network:
 *  1. Scan the source for `name(` calls inside `{{ }}` and `{% %}` that are
 *     not a macro, a `set` target, a loop or macro parameter, a method call,
 *     or a global every renderer provides. This finds the call whether or not
 *     any conversation reaches its branch.
 *  2. Render a small fixed conversation set (plain, multi-turn, tool call)
 *     with @huggingface/jinja and record which cases fail and how. A
 *     deliberate `raise_exception(...)` is the template's own refusal and is
 *     reported apart from interpreter failures.
 *
 * Neither pass claims the template renders correctly anywhere; a pass means
 * "nothing undefined is called, and these conversations rendered".
 */
import { Template } from '@huggingface/jinja';

export const PORTABILITY_RENDERER = '@huggingface/jinja';

/** Globals a chat template may call without defining them: Jinja's own plus what transformers, vLLM and llama.cpp provide. */
const KNOWN_CALLABLES = new Set([
  'range', 'dict', 'namespace', 'cycler', 'joiner', 'lipsum', 'loop', 'caller', 'super', 'self', 'varargs', 'kwargs',
  'raise_exception', 'strftime_now',
]);

/** Words that can sit before `(` in an expression without being calls. */
const NOT_CALLS = new Set([
  'if', 'elif', 'else', 'for', 'in', 'not', 'and', 'or', 'is', 'set', 'macro', 'call', 'filter', 'with', 'endif', 'endfor',
  'return', 'block', 'include', 'import', 'from', 'as', 'recursive', 'none', 'None', 'true', 'false', 'True', 'False',
]);

const TAG = /\{\{-?([\s\S]*?)-?\}\}|\{%-?([\s\S]*?)-?%\}/g;

function stripStrings(s: string): string {
  return s.replace(/'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*"/g, '""');
}

export interface UndefinedCall { name: string; count: number }

/** Callables the template calls but never defines, in first-seen order. */
export function undefinedCalls(template: string): UndefinedCall[] {
  const defined = new Set<string>();
  const calls = new Map<string, number>();
  const tags: string[] = [];
  for (const m of template.matchAll(TAG)) tags.push(stripStrings(m[1] ?? m[2] ?? ''));
  for (const body of tags) {
    const macro = body.match(/^\s*macro\s+([A-Za-z_]\w*)\s*\(([^)]*)\)/);
    if (macro) {
      defined.add(macro[1]);
      for (const p of macro[2].split(',')) {
        const n = p.split('=')[0].trim();
        if (n) defined.add(n);
      }
    }
    const set = body.match(/^\s*set\s+([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)/);
    if (set) for (const n of set[1].split(',')) defined.add(n.trim());
    const loop = body.match(/^\s*for\s+([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s+in\b/);
    if (loop) for (const n of loop[1].split(',')) defined.add(n.trim());
    const imp = body.match(/^\s*from\s+\S+\s+import\s+(.+)$/);
    if (imp) for (const n of imp[1].split(',')) defined.add(n.trim().split(/\s+as\s+/).pop()!.trim());
  }
  for (const body of tags) {
    if (/^\s*macro\s/.test(body)) continue;
    for (const m of body.matchAll(/([A-Za-z_]\w*)\s*\(/g)) {
      const name = m[1];
      // A method (`x.items()`), a filter with arguments (`| default('')`) or a
      // test with arguments (`is divisibleby(2)`) is not a free call.
      const before = body.slice(0, m.index);
      if (/(\.|\|\s*|\bis\s+(not\s+)?)$/.test(before) || /\w$/.test(before)) continue;
      if (NOT_CALLS.has(name) || KNOWN_CALLABLES.has(name) || defined.has(name)) continue;
      calls.set(name, (calls.get(name) ?? 0) + 1);
    }
  }
  return [...calls].map(([name, count]) => ({ name, count }));
}

const TOOL = {
  type: 'function',
  function: { name: 'get_weather', description: 'Current weather for a city.', parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] } },
};

/** The tool result every tool case carries; `toolResultDropped` looks for `TOOL_MARK` in the rendered text (a renderer that stringifies a list escapes the quotes, so the bare word is what survives every form). */
const TOOL_RESULT = '{"temp_c": 18}';
const TOOL_MARK = 'temp_c';
/** The user text of the parts-form user case; rendering it shows the template reads content parts at all. */
const USER_TEXT = 'Hello from parts.';

/**
 * Small, fixed and branch-covering: no system turn, a system turn, a tool call
 * with tools[] set and the result as a string, and the same tool call with the
 * result as a list of content parts, which is how vLLM and SGLang hand a tool
 * message to the template.
 */
const CASES: { name: string; messages: Record<string, unknown>[]; tools: unknown[] | null }[] = [
  { name: 'user', messages: [{ role: 'user', content: 'Hello.' }], tools: null },
  { name: 'user-parts', messages: [{ role: 'user', content: [{ type: 'text', text: USER_TEXT }] }], tools: null },
  { name: 'system+multi-turn', messages: [{ role: 'system', content: 'Be brief.' }, { role: 'user', content: 'Name a prime.' }, { role: 'assistant', content: 'Seven.' }, { role: 'user', content: 'Another.' }], tools: null },
  {
    name: 'tools',
    messages: [
      { role: 'user', content: 'Weather in Paris?' },
      { role: 'assistant', content: '', tool_calls: [{ id: 'call00001', type: 'function', function: { name: 'get_weather', arguments: { city: 'Paris' } } }] },
      { role: 'tool', tool_call_id: 'call00001', name: 'get_weather', content: TOOL_RESULT },
    ],
    tools: [TOOL],
  },
  {
    name: 'tools-parts',
    messages: [
      { role: 'user', content: 'Weather in Paris?' },
      { role: 'assistant', content: '', tool_calls: [{ id: 'call00001', type: 'function', function: { name: 'get_weather', arguments: { city: 'Paris' } } }] },
      { role: 'tool', tool_call_id: 'call00001', name: 'get_weather', content: [{ type: 'text', text: TOOL_RESULT }] },
    ],
    tools: [TOOL],
  },
];

export type CaseResult = { case: string; ok: true } | { case: string; ok: false; raised: boolean; message: string };

export interface TemplatePortability {
  renderer: string;
  /** False when the renderer could not parse the template at all. */
  parsed: boolean;
  parseError?: string;
  undefinedCalls: UndefinedCall[];
  cases: CaseResult[];
  /**
   * True when the template reads content parts for a user turn (`user-parts`
   * renders the text), renders the tool result in the string form (`tools`),
   * and drops it in the parts form (`tools-parts`). vLLM's content-format
   * auto-detection hands the template parts only when the template handles
   * them somewhere, so a template that is parts-aware for user turns and
   * string-only for tool turns is the shape that loses tool output on vLLM
   * and SGLang: GLM-5.1 until its 2026-04-16 commit. A template that handles
   * strings everywhere gets strings and is not flagged. Null when a case did
   * not render or the string case does not show the result either.
   */
  toolResultDropped: boolean | null;
}

export function checkTemplatePortability(template: string, specials: { bos_token?: string | null; eos_token?: string | null } = {}): TemplatePortability {
  const out: TemplatePortability = { renderer: PORTABILITY_RENDERER, parsed: true, undefinedCalls: undefinedCalls(template), cases: [], toolResultDropped: null };
  const rendered: Record<string, string> = {};
  let t: Template;
  try {
    t = new Template(template);
  } catch (e) {
    return { ...out, parsed: false, parseError: String((e as Error).message ?? e).slice(0, 200) };
  }
  for (const c of CASES) {
    try {
      rendered[c.name] = t.render({
        messages: structuredClone(c.messages), tools: c.tools ? structuredClone(c.tools) : null, documents: null,
        add_generation_prompt: true, bos_token: specials.bos_token ?? '', eos_token: specials.eos_token ?? '',
      });
      out.cases.push({ case: c.name, ok: true });
    } catch (e) {
      const message = String((e as Error).message ?? e).slice(0, 200);
      // raise_exception surfaces as a plain Error carrying the template's own message.
      const raised = (e as Error).name === 'Error' && !/^(Unknown|Cannot|Expected|Invalid|Unexpected|Variable|Unsupported|Unable|Not )/.test(message);
      out.cases.push({ case: c.name, ok: false, raised, message });
    }
  }
  const partsAware = rendered['user-parts']?.includes(USER_TEXT) ?? false;
  if (partsAware && rendered.tools?.includes(TOOL_MARK) && rendered['tools-parts'] !== undefined) out.toolResultDropped = !rendered['tools-parts'].includes(TOOL_MARK);
  else if (rendered['user-parts'] !== undefined && rendered.tools !== undefined && rendered['tools-parts'] !== undefined && rendered.tools.includes(TOOL_MARK)) out.toolResultDropped = false;
  return out;
}

/** A special token as tokenizer_config.json stores it: a string, or an AddedToken object with `content`. */
export function specialTokenText(v: unknown): string | null {
  if (typeof v === 'string') return v;
  if (v && typeof v === 'object' && typeof (v as { content?: unknown }).content === 'string') return (v as { content: string }).content;
  return null;
}
