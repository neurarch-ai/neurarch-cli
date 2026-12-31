/** @vitest-environment node */
import { describe, it, expect, vi } from 'vitest';
import { loadPolicy, parsePresetRef, parsePolicyText, type PresetSource } from './load';

/** No network in tests: every preset comes from these maps, and anything else throws. */
function source(local: Record<string, string> = {}, github: Record<string, string> = {}) {
  const fetchGithub = vi.fn(async ({ org, repo, path, tag }: { org: string; repo: string; path: string; tag?: string }) => {
    const k = `${org}/${repo}/${path}${tag ? `#${tag}` : ''}`;
    if (!(k in github)) throw new Error(`404 ${k}`);
    return github[k];
  });
  const readLocal = vi.fn(async (p: string) => {
    if (!(p in local)) throw new Error(`ENOENT ${p}`);
    return local[p];
  });
  return { src: { readLocal, fetchGithub } as PresetSource, fetchGithub, readLocal };
}

describe('preset references', () => {
  it('parses the three sources', () => {
    expect(parsePresetRef('neurarch>strict')).toMatchObject({ kind: 'neurarch', name: 'strict' });
    expect(parsePresetRef('local>policies/base')).toMatchObject({ kind: 'local', path: 'policies/base' });
    expect(parsePresetRef('github>acme/neurarch-policy')).toMatchObject({ kind: 'github', org: 'acme', repo: 'neurarch-policy', path: undefined, tag: undefined });
    expect(parsePresetRef('github>acme/np//teams/ml.yml#v3')).toMatchObject({ org: 'acme', repo: 'np', path: 'teams/ml.yml', tag: 'v3' });
    expect(parsePresetRef('npm>@acme/x')).toBeNull();
  });
});

describe('loadPolicy', () => {
  it('a built-in preset needs no source at all', async () => {
    const { src, fetchGithub, readLocal } = source();
    const r = await loadPolicy('version: 1\nextends: neurarch>strict\n', '.neurarch.yml', src);
    expect(r.errors).toEqual([]);
    expect(r.policy!.rules['memory/*']).toBe('block');
    expect(r.policy!.presets).toEqual(['neurarch>strict']);
    expect(fetchGithub).not.toHaveBeenCalled();
    expect(readLocal).not.toHaveBeenCalled();
  });

  it('presets merge first, in order, and the local file wins', async () => {
    const { src } = source(
      { 'policies/base.yml': 'version: 1\ndefaults: { gpu: a100-80g, seq_len: 2048 }\nrules: { layout/pipeline-bubble: block, serve/rope-static: off }\nbudget: { max_cost_per_run_usd: 100, cards_allowed: [a100] }\n' },
      { 'acme/np/default.yml': 'version: 1\ndefaults: { gpu: h100 }\nrules: { layout/pipeline-bubble: warn }\nbudget: { cards_allowed: [h100] }\n' },
    );
    const r = await loadPolicy(`version: 1
extends: [local>policies/base, github>acme/np]
rules: { serve/rope-static: warn }
`, '.neurarch.yml', src);
    expect(r.errors).toEqual([]);
    const p = r.policy!;
    expect(p.presets).toEqual(['local>policies/base', 'github>acme/np']);
    expect(p.defaults).toEqual({ gpu: 'h100', seq_len: 2048 });     // github preset over local preset, key by key
    expect(p.rules['layout/pipeline-bubble']).toBe('warn');        // later preset wins
    expect(p.rules['serve/rope-static']).toBe('warn');             // the file wins over both
    expect(p.budget).toEqual({ max_cost_per_run_usd: 100, cards_allowed: ['h100'] }); // lists are replaced, not concatenated
  });

  it('a github preset with no path tries default.yml, then .neurarch.yml, at the tag', async () => {
    const { src, fetchGithub } = source({}, { 'acme/np/.neurarch.yml#v2': 'version: 1\nrules: { lint/*: off }\n' });
    const r = await loadPolicy('version: 1\nextends: github>acme/np#v2\n', '.neurarch.yml', src);
    expect(r.errors).toEqual([]);
    expect(fetchGithub.mock.calls.map((c) => c[0].path)).toEqual(['default.yml', '.neurarch.yml']);
    expect(r.policy!.rules['lint/*']).toBe('off');
  });

  it('nested extends resolve depth first, local paths relative to the file that names them', async () => {
    const { src, readLocal } = source({
      'policies/team.yml': 'version: 1\nextends: local>shared/org\nrules: { layout/tp-crosses-node: info }\n',
      'policies/shared/org.yml': 'version: 1\nrules: { layout/tp-crosses-node: block, layout/stage-imbalance: block }\n',
    });
    const r = await loadPolicy('version: 1\nextends: local>policies/team.yml\n', '.neurarch.yml', src);
    expect(r.errors).toEqual([]);
    expect(readLocal.mock.calls.map((c) => c[0])).toEqual(['policies/team.yml', 'policies/shared/org.yml']);
    expect(r.policy!.rules).toEqual({ 'layout/tp-crosses-node': 'info', 'layout/stage-imbalance': 'block' });
  });

  it('waivers accumulate and remember where they were written', async () => {
    const { src } = source({ 'p.yml': 'version: 1\nwaivers:\n  - rule: serve/rope-static\n    owner: platform\n    reason: org-wide\n' });
    const r = await loadPolicy('version: 1\nextends: local>p.yml\nwaivers:\n  - rule: layout/tp-heads\n    owner: "@a"\n    reason: r\n', '.neurarch.yml', src);
    expect(r.policy!.waivers.map((w) => [w.rule, w.origin.kind, w.origin.line])).toEqual([
      ['serve/rope-static', 'preset', 3],
      ['layout/tp-heads', 'policy', 4],
    ]);
  });

  it('ignore_presets skips a reference anywhere in the chain', async () => {
    const { src } = source({ 'p.yml': 'version: 1\nextends: neurarch>strict\n' });
    const r = await loadPolicy('version: 1\nextends: local>p.yml\nignore_presets: [neurarch>strict]\n', '.neurarch.yml', src);
    expect(r.errors).toEqual([]);
    expect(r.policy!.presets).toEqual(['local>p.yml']);
    expect(r.policy!.rules).toEqual({});
  });

  it('a cycle, a missing preset and a bad preset are errors, not a half-read policy', async () => {
    const cyc = source({ 'a.yml': 'version: 1\nextends: local>b.yml\n', 'b.yml': 'version: 1\nextends: local>a.yml\n' });
    expect((await loadPolicy('version: 1\nextends: local>a.yml\n', '.neurarch.yml', cyc.src)).errors[0]).toMatch(/cycle/);
    const miss = source();
    const r = await loadPolicy('version: 1\nextends: github>acme/nothing\n', '.neurarch.yml', miss.src);
    expect(r.policy).toBeUndefined();
    expect(r.errors[0]).toMatch(/cannot read preset github>acme\/nothing/);
    const bad = source({ 'p.yml': 'version: 1\nrules: { x: maybe }\n' });
    expect((await loadPolicy('version: 1\nextends: local>p.yml\n', '.neurarch.yml', bad.src)).errors[0]).toMatch(/local>p.yml: `rules`/);
    expect((await loadPolicy('version: 1\nextends: neurarch>nope\n', '.neurarch.yml', bad.src)).errors[0]).toMatch(/no built-in preset neurarch>nope/);
  });

  it('a renamed rule keeps an override and a waiver working, and says so', async () => {
    const { src } = source({ 'p.yml': 'version: 1\nrenamed_rules: { serve/old-context: serve/context-over-derived }\n' });
    const r = await loadPolicy(`version: 1
extends: local>p.yml
rules: { serve/old-context: block }
waivers:
  - rule: serve/old-context
    owner: o
    reason: r
`, '.neurarch.yml', src);
    expect(r.policy!.rules).toEqual({ 'serve/context-over-derived': 'block' });
    expect(r.policy!.waivers[0].rule).toBe('serve/context-over-derived');
    expect(r.findings.filter((f) => f.rule === 'policy/rule-renamed')).toHaveLength(2);
  });

  it('a namespace no checker uses is a warning: as written it matches nothing', async () => {
    const r = await loadPolicy('version: 1\nrules: { lyout/tp-heads: off }\n', '.neurarch.yml', source().src);
    expect(r.findings).toEqual([expect.objectContaining({ rule: 'policy/unknown-rule', severity: 'warn' })]);
  });

  it('YAML errors carry the line', () => {
    const r = parsePolicyText('version: 1\nrules:\n  a: [\n', '.neurarch.yml');
    expect(r.errors[0]).toMatch(/\.neurarch\.yml: YAML/);
  });
});
