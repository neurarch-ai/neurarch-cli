import { describe, it, expect } from 'vitest';
import { checkTemplatePortability, undefinedCalls, specialTokenText } from './templatePortability';

// The shape of lmstudio-ai/lmstudio-bug-tracker#2012: a macro called only on
// the tools branch, never defined. Plain chat renders; tools[] fails.
const CALLS_UNDEFINED_ON_TOOLS = `{%- for m in messages %}<|turn>{{ m.role }}
{{ m.content }}{%- endfor %}
{%- if tools %}{%- for t in tools %}{{ format_type_argument(t.function.parameters.type) }}{%- endfor %}{%- endif %}
{%- if add_generation_prompt %}<|turn>model
{% endif %}`;

describe('undefinedCalls', () => {
  it('finds a macro that is called and never defined', () => {
    expect(undefinedCalls(CALLS_UNDEFINED_ON_TOOLS)).toEqual([{ name: 'format_type_argument', count: 1 }]);
  });

  it('accepts macros, set targets, loop variables and parameters', () => {
    const t = `{%- macro fmt(x, sep=', ') -%}{{ x }}{%- endmacro -%}{%- set render = fmt -%}
{%- for item in messages %}{{ fmt(item.content) }}{{ render(item.role) }}{%- endfor %}`;
    expect(undefinedCalls(t)).toEqual([]);
  });

  it('ignores methods, filters and tests with arguments, and the globals renderers provide', () => {
    const t = `{{ messages[0].content.split(' ') | join(', ') }}{{ x | default('') }}{{ tools | tojson(indent=2) }}
{%- if loop.index is divisibleby(2) %}{{ raise_exception('no') }}{% endif %}{{ strftime_now('%Y') }}{%- set ns = namespace(a=1) %}
{{ messages | selectattr('role', 'equalto', 'user') | map(attribute='content') | list }}{{ range(3) | list }}`;
    expect(undefinedCalls(t)).toEqual([]);
  });

  it('does not read a name inside a string literal as a call', () => {
    expect(undefinedCalls(`{{ 'call format_x(y) now' }}`)).toEqual([]);
  });
});

describe('checkTemplatePortability', () => {
  it('reproduces #2012: plain cases render, the tools case fails', () => {
    const r = checkTemplatePortability(CALLS_UNDEFINED_ON_TOOLS);
    expect(r.parsed).toBe(true);
    expect(r.cases.find(c => c.case === 'user')?.ok).toBe(true);
    const tools = r.cases.find(c => c.case === 'tools');
    expect(tools?.ok).toBe(false);
    expect(tools && !tools.ok && tools.raised).toBe(false);
  });

  it('records a deliberate raise_exception as the template refusing, not an interpreter failure', () => {
    const r = checkTemplatePortability(`{%- if messages[0].role == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}{{ messages[-1].content }}`);
    const sys = r.cases.find(c => c.case === 'system+multi-turn');
    expect(sys && !sys.ok && sys.raised).toBe(true);
  });

  it('reports a parse failure without throwing', () => {
    const r = checkTemplatePortability('{% if %}');
    expect(r.parsed).toBe(false);
    expect(r.parseError).toBeTruthy();
  });

  // GLM-5.1 before 2026-04-16: user turns read content parts (so vLLM's auto
  // detection hands the template parts), the tool branch writes the content
  // only when it is a string, so a tool result arriving as parts renders empty.
  const JOIN = '{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{{ p.text }}{% endfor %}{% endif %}';
  const TOOL_STRING_ONLY = `{%- for m in messages %}{%- if m.role == 'tool' %}<tool_response>{% if m.content is string %}{{ m.content }}{% endif %}</tool_response>{%- else %}${JOIN}{%- endif %}{%- endfor %}`;
  const TOOL_PARTS_AWARE = `{%- for m in messages %}{%- if m.role == 'tool' %}<tool_response>${JOIN}</tool_response>{%- else %}${JOIN}{%- endif %}{%- endfor %}`;
  const ALL_STRING = `{%- for m in messages %}{%- if m.role == 'tool' %}<tool_response>{{ m.content }}</tool_response>{%- else %}{{ m.content }}{%- endif %}{%- endfor %}`;

  it('flags a parts-aware template whose tool branch drops content parts, and clears one that joins them', () => {
    expect(checkTemplatePortability(TOOL_STRING_ONLY).toolResultDropped).toBe(true);
    expect(checkTemplatePortability(TOOL_PARTS_AWARE).toolResultDropped).toBe(false);
  });

  it('does not flag a template that handles strings everywhere: vLLM then passes strings', () => {
    expect(checkTemplatePortability(ALL_STRING).toolResultDropped).toBe(false);
  });

  it('says nothing about parts when the string case does not show the result or a tool case failed', () => {
    expect(checkTemplatePortability(`{{ messages[0].content }}`).toolResultDropped).toBeNull();
    expect(checkTemplatePortability(CALLS_UNDEFINED_ON_TOOLS).toolResultDropped).toBeNull();
  });
});

describe('specialTokenText', () => {
  it('reads a string or an AddedToken object', () => {
    expect(specialTokenText('<s>')).toBe('<s>');
    expect(specialTokenText({ content: '</s>', lstrip: false })).toBe('</s>');
    expect(specialTokenText(null)).toBeNull();
  });
});
