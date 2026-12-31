/** @vitest-environment node */
import { describe, it, expect } from 'vitest';
import { parseInlineWaivers } from './inline';
import { resolveWaivers, matchWaiver } from './waivers';

const SCRIPT = `#!/bin/bash
#SBATCH --gres=gpu:h100:4
# neurarch-ignore: serve/context-over-derived reason="YaRN validated to 64k" owner=@ana expires=2026-12-01
vllm serve Qwen/Qwen3-8B -tp 4 --max-model-len 65536   # neurarch-ignore: serve/rope-static,serve/kv-under-one-sequence owner=ops reason='canary only'
-- neurarch-ignore: memory/training-peak-over-card owner=x reason=y created=2026-10-01
// NEURARCH-IGNORE: layout/pipeline-bubble owner=li reason=fixed
# neurarch-ignore: * owner=x reason=y
# neurarch-ignore: layout/tp-heads owner=x reason=y until=2026-12-01
`;

describe('inline waivers', () => {
  const r = parseInlineWaivers(SCRIPT, 'deploy/serve.sh');

  it('reads #, //, -- markers, rule lists, quoted values, and the line', () => {
    expect(r.waivers.map((w) => [w.rule, w.origin.line, w.owner, w.reason])).toEqual([
      ['serve/context-over-derived', 3, '@ana', 'YaRN validated to 64k'],
      ['serve/rope-static', 4, 'ops', 'canary only'],
      ['serve/kv-under-one-sequence', 4, 'ops', 'canary only'],
      ['memory/training-peak-over-card', 5, 'x', 'y'],
      ['layout/pipeline-bubble', 6, 'li', 'fixed'],
      ['layout/tp-heads', 8, 'x', 'y'],
    ]);
    expect(r.waivers[0].expires).toBe('2026-12-01');
    expect(r.waivers[3].created).toBe('2026-10-01');
    expect(r.waivers.every((w) => w.origin.kind === 'inline' && w.origin.file === 'deploy/serve.sh')).toBe(true);
  });

  it('a bare * and an unknown key are reported, not guessed', () => {
    expect(r.problems).toEqual([
      { line: 7, message: expect.stringMatching(/a bare \* is not accepted inline/) },
      { line: 8, message: expect.stringMatching(/unknown key until/) },
    ]);
  });

  it('goes through the same engine: no expiry is created + 30 days, from git blame of that line', () => {
    const blamed: number[] = [];
    const { waivers } = resolveWaivers(r.waivers, {
      now: () => new Date('2026-10-18T00:00:00Z'),
      createdFromBlame: (w) => { blamed.push(w.origin.line!); return '2026-10-10'; },
    });
    expect(waivers[1]).toMatchObject({ created: '2026-10-10', createdSource: 'git-blame', expires: '2026-11-09', expiresSource: 'defaulted' });
    expect(blamed).not.toContain(5); // created= was written on line 5
    const f = { checker: 'serve' as const, rule: 'serve/rope-static', severity: 'warn' as const, title: 't', path: 'deploy/serve.sh' };
    expect(matchWaiver(waivers, f, {})?.origin.line).toBe(4);
  });
});
