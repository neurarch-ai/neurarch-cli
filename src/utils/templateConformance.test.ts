import { describe, it, expect } from 'vitest';
import { checkParity, checkRevision, engineForm, toParts, renderConformanceText } from './templateConformance';

// Reads content as a string only.
const STRING_ONLY = "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}\n{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}";
// Joins parts for every role.
const JOIN = '{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{{ p.text }}{% endfor %}{% endif %}';
const PARTS_AWARE = `{% for m in messages %}<|{{ m.role }}|>${JOIN}\n{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}`;
// GLM-5.1 before 2026-04-16: parts for user turns, string only for tool turns.
const TOOL_STRING_ONLY = `{% for m in messages %}{% if m.role == 'tool' %}<tool_response>{% if m.content is string %}{{ m.content }}{% endif %}</tool_response>{% else %}<|{{ m.role }}|>${JOIN}{% endif %}\n{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}`;

describe('engineForm', () => {
  it('the reference is always string; an engine passes parts only to a template that reads them', () => {
    expect(engineForm(PARTS_AWARE, 'reference')).toBe('string');
    expect(engineForm(PARTS_AWARE, 'vllm')).toBe('parts');
    expect(engineForm(STRING_ONLY, 'vllm')).toBe('string');
  });
  it('toParts keeps empty assistant content and tool results as strings, as vLLM 0.33.0 does', () => {
    expect(toParts([{ role: 'assistant', content: '' }, { role: 'user', content: 'hi' }, { role: 'tool', content: 'r' }])).toEqual([{ role: 'assistant', content: '' }, { role: 'user', content: [{ type: 'text', text: 'hi' }] }, { role: 'tool', content: 'r' }]);
    expect(toParts([{ role: 'tool', content: 'r' }], { toolParts: true })).toEqual([{ role: 'tool', content: [{ type: 'text', text: 'r' }] }]);
  });
});

describe('checkParity', () => {
  it('a template that handles parts everywhere sends the reference prompt', () => {
    expect(checkParity(PARTS_AWARE, 'vllm').verdict).toBe('same');
  });
  it('a string-only template is handed strings, so it matches too', () => {
    expect(checkParity(STRING_ONLY, 'vllm').verdict).toBe('same');
  });
  it('the GLM-5.1 shape: same on vLLM 0.33.0 (tool results stay strings), different when tool results arrive as parts', () => {
    expect(checkParity(TOOL_STRING_ONLY, 'vllm').verdict).toBe('same');
    const r = checkParity(TOOL_STRING_ONLY, 'vllm', {}, { toolParts: true });
    expect(r.verdict).toBe('different');
    expect(r.rightForm).toBe('parts');
    expect(r.cases.filter((c) => c.status === 'different').map((c) => c.case)).toEqual(['tool-call']);
    const d = r.cases.find((c) => c.case === 'tool-call')!;
    expect(d.status === 'different' && d.left).toContain('temp_c');
    expect(d.status === 'different' && d.right).not.toContain('temp_c');
  });
  it('an unparseable template is not comparable, never same', () => {
    expect(checkParity('{% if %}', 'sglang').verdict).toBe('unrendered');
  });
});

describe('checkRevision', () => {
  it('the GLM-5.1 fix moves the prompt when tool results arrive as parts, and only on the tool case', () => {
    const fixed = TOOL_STRING_ONLY.replace('{% if m.content is string %}{{ m.content }}{% endif %}', JOIN);
    expect(checkRevision(TOOL_STRING_ONLY, fixed, 'vllm').verdict).toBe('same');
    const r = checkRevision(TOOL_STRING_ONLY, fixed, 'vllm', {}, {}, { toolParts: true });
    expect(r.verdict).toBe('different');
    expect(r.cases.filter((c) => c.status === 'different').map((c) => c.case)).toEqual(['tool-call']);
    expect(checkRevision(TOOL_STRING_ONLY, fixed, 'reference').verdict).toBe('same');
  });
  it('a re-formatted template is the same prompt', () => {
    const reformatted = STRING_ONLY.replace('{% for m in messages %}', '{#- same output -#}{% for m in messages %}');
    expect(checkRevision(STRING_ONLY, reformatted, 'vllm').verdict).toBe('same');
  });
  it('the text report names the first difference and never prints a whole prompt', () => {
    const r = checkRevision(STRING_ONLY, STRING_ONLY.replace('\n{% endfor', '\n\n{% endfor'), 'vllm');
    const text = renderConformanceText(r, { left: 'abc1234', right: 'def5678' });
    expect(text).toMatch(/^DIFFERENT prompt/);
    expect(text).toContain('different   system+user at char');
  });
});

describe('a parts-aware template that prints system content directly (Gemma 4 shape)', () => {
  it('differs from the reference on the system turn, as vLLM 0.33.0 end to end showed', () => {
    const t = `{% for m in messages %}{% if m.role == 'system' %}<sys>{{ m.content if m.content is string else m.content[0].text ~ ' ' }}</sys>{% else %}<|{{ m.role }}|>${JOIN}{% endif %}\n{% endfor %}`;
    const r = checkParity(t, 'vllm');
    expect(r.verdict).toBe('different');
    expect(r.cases.filter((c) => c.status === 'different').map((c) => c.case)).toEqual(['system+user']);
  });
});
