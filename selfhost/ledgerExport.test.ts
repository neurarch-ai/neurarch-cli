/** @vitest-environment node */
// The admission record as files: the range, the CSV, the JSON and the audit pack. One module serves the
// hosted API, the CLI and the self-hosted verifier, so these cases pin all three.
import { describe, it, expect } from 'vitest';
import { auditPack, auditPackReadme, csvCell, inLedgerRange, ledgerCsv, ledgerCsvRecord, ledgerExportJson, parseLedgerRange, LEDGER_CSV_COLUMNS } from './ledgerExport.mjs';

const SHA = 'b968826d9c46dd6066d109eabc6255188de91218';
const gate = (at: string, over: Record<string, unknown> = {}) => ({
  kind: 'gate', at, ran_at: at, tool: { name: 'neurarch', version: '0.5.4' },
  subject: { repo: 'acme/serving', commit: SHA, ref: 'main', by: 'dana', run_url: 'https://github.com/acme/serving/actions/runs/7' },
  verdict: 'refuse', exit: 1, because: ['1 high scan finding', '1 launch blocker'],
  counts: { scan: { high: 1, medium: 0, low: 0 }, serve: { block: 1, warn: 0 }, prompt_differs: 0, unread: 0 },
  models: [{ id: 'Qwen/Qwen3-8B', pinned: SHA, resolved_to: SHA, adapter_of: null }, { id: 'acme/lora', pinned: null, resolved_to: null, adapter_of: 'Qwen/Qwen3-8B' }],
  launches: [{ file: 'serve.sh', model: 'Qwen/Qwen3-8B', engine: 'vllm', engine_version: 'vLLM 0.28.0', engine_version_assumed: false, card: 'l4', gpus: 2, rules: ['tp-heads'] }],
  prompts: [], not_checked: [], ...over,
});

describe('the range', () => {
  it('is UTC days, both inclusive, either optional', () => {
    expect(parseLedgerRange({ since: '2026-11-01', until: '2026-11-30' })).toEqual({ since: '2026-11-01', until: '2026-11-30', from: '2026-11-01T00:00:00.000Z', before: '2026-12-01T00:00:00.000Z' });
    expect(parseLedgerRange({})).toEqual({ since: null, until: null, from: null, before: null });
    expect(parseLedgerRange({ since: '2026-02-30' })).toHaveProperty('error');
    expect(parseLedgerRange({ since: '11/01/2026' })).toHaveProperty('error');
    expect(parseLedgerRange({ since: '2026-11-02', until: '2026-11-01' })).toEqual({ error: 'since (2026-11-02) is after until (2026-11-01).' });
    const r = parseLedgerRange({ since: '2026-11-01', until: '2026-11-01' }) as never;
    expect(inLedgerRange({ at: '2026-11-01T23:59:59.999Z' }, r)).toBe(true);
    expect(inLedgerRange({ at: '2026-11-02T00:00:00.000Z' }, r)).toBe(false);
    expect(inLedgerRange({ at: '2026-10-31T23:59:59.999Z' }, r)).toBe(false);
    // the table's received_at wins over the row's own time
    expect(inLedgerRange({ received_at: '2026-11-01T05:00:00Z', row: { at: '2026-10-01T00:00:00Z' } }, r)).toBe(true);
    expect(inLedgerRange({ kind: 'gate' }, r)).toBe(false);
    expect(inLedgerRange({ kind: 'gate' }, parseLedgerRange({}) as never)).toBe(true);
  });
});

describe('the CSV', () => {
  it('one line per record, cells read from the row as written, the verdict never changed by an override', () => {
    const over = gate('2026-11-20T10:00:00.000Z', { override: { by: 'dana@acme.dev', reason: 'hotfix, ops approved "INC-42"', at: '2026-11-20T10:00:00.000Z' } });
    const r = ledgerCsvRecord({ received_at: '2026-11-20T10:00:01Z', kind: 'gate', verdict: 'refuse', row: over });
    expect(Object.keys(r)).toEqual(LEDGER_CSV_COLUMNS);
    expect(r).toEqual({
      received_at: '2026-11-20T10:00:01Z', kind: 'gate', verdict: 'refuse', override_by: 'dana@acme.dev', override_reason: 'hotfix, ops approved "INC-42"',
      repo: 'acme/serving', commit: SHA, ref: 'main', by: 'dana', run_url: 'https://github.com/acme/serving/actions/runs/7',
      models: `Qwen/Qwen3-8B@${SHA}; acme/lora@unpinned`, launches: 'serve.sh: vLLM 0.28.0 on 2 x l4', because: '1 high scan finding; 1 launch blocker',
    });
    const csv = ledgerCsv([over, gate('2026-11-21T00:00:00.000Z', { verdict: 'admit', because: [], subject: { repo: null, commit: null, ref: null, by: null, run_url: null } })]);
    const lines = csv.split('\r\n');
    expect(lines[0]).toBe(LEDGER_CSV_COLUMNS.join(','));
    expect(lines[1]).toContain(',refuse,dana@acme.dev,"hotfix, ops approved ""INC-42""",acme/serving,');
    expect(lines[2]).toMatch(/^2026-11-21T00:00:00.000Z,gate,admit,,,,,,,,/);
    expect(lines).toHaveLength(4);
  });

  it('a cell a spreadsheet would run as a formula is shown as text', () => {
    expect(csvCell('=HYPERLINK("x")')).toBe(`"'=HYPERLINK(""x"")"`);
    expect(csvCell('@SUM(1)')).toBe("'@SUM(1)");
    expect(csvCell('-1+1')).toBe("'-1+1");
    expect(csvCell('acme/serving')).toBe('acme/serving');
    expect(csvCell(null)).toBe('');
    expect(csvCell('a\nb')).toBe('"a\nb"');
  });

  it('submits, admissions and outcomes get the columns they have', () => {
    expect(ledgerCsvRecord({ kind: 'submit', at: 't', source: 'slurm', decision: 'reject', model: 'Qwen/Qwen3-8B', requests: [{ card: 'A10G', count: 1, action: 'refuse', rule: 'admission/cost-cap' }], override: { how: '.neurarch.yml waiver', by: '@ops', reason: 'canary' }, not_judged: null }))
      .toMatchObject({ verdict: 'reject', override_by: '@ops', override_reason: 'canary', models: 'Qwen/Qwen3-8B', launches: '1 x A10G: refuse (admission/cost-cap)' });
    expect(ledgerCsvRecord({ kind: 'admission', at: 't', verdict: 'not-judged', workload: { namespace: 'ml', kind: 'Pod', name: 'w' }, override: { how: 'neurarch.com/skip annotation', by: 'dana' }, rules: [], containers: [{ model: 'a/b', pinned: false }] }))
      .toMatchObject({ verdict: 'not-judged', override_by: 'dana', override_reason: 'neurarch.com/skip annotation', models: 'a/b@unpinned', launches: 'ml/Pod/w' });
    expect(ledgerCsvRecord({ kind: 'outcome', at: 't', result: 'oom', workload: { namespace: 'ml', name: 'w' } })).toMatchObject({ verdict: 'oom', launches: 'ml/w' });
  });
});

describe('the JSON and the audit pack', () => {
  const rows = [
    gate('2026-11-20T10:00:00.000Z', { override: { by: 'dana', reason: 'hotfix\nfor INC-42', at: '2026-11-20T10:00:00.000Z' } }),
    gate('2026-11-21T10:00:00.000Z', { verdict: 'review', exit: 0, because: ['1 medium scan finding'] }),
    gate('2026-11-22T10:00:00.000Z', { verdict: 'admit', exit: 0, because: [] }),
    { kind: 'outcome', at: '2026-11-22T11:00:00.000Z', workload: { namespace: 'ml', name: 'w' }, result: 'completed', measured: {} },
  ];
  const meta = { since: '2026-11-20', until: '2026-11-22', exportedAt: '2026-11-29T00:00:00.000Z', source: 'https://www.neurarch.com/api/v1/ledger', tool: 'neurarch 0.5.4' };

  it('JSON keeps every row as stored, with the range and whether the cap cut it', () => {
    const j = ledgerExportJson(rows.map((row) => ({ received_at: row.at, kind: row.kind, verdict: null, row })), meta);
    expect(j).toMatchObject({ exported_at: meta.exportedAt, range: { since: '2026-11-20', until: '2026-11-22' }, count: 4, truncated: false });
    expect(j.rows).toEqual(rows);
  });

  it('the README counts what is in the pack and lists every override with who, when and why', () => {
    const md = auditPackReadme(rows, meta);
    expect(md).toContain('Range: 2026-11-20 to 2026-11-22 (UTC days, both inclusive).');
    expect(md).toContain('Records: 4, received from 2026-11-20T10:00:00.000Z to 2026-11-22T11:00:00.000Z.');
    expect(md).toContain('- gate: 3');
    expect(md).toContain('- outcome: 1');
    expect(md).toContain('| refuse | 1 | 1 |');
    expect(md).toContain('| review | 1 | 0 |');
    expect(md).toContain('| admit | 1 | 0 |');
    expect(md).toContain(`- 2026-11-20T10:00:00.000Z: gate on acme/serving@${SHA.slice(0, 12)} (main), verdict refuse (1 high scan finding; 1 launch blocker). Overridden by dana: hotfix for INC-42. Run: https://github.com/acme/serving/actions/runs/7`);
    // plain and factual: no claim about any standard
    expect(md).not.toMatch(/EU AI Act|SOC ?2|ISO|complian|certif/i);
    expect(md).not.toMatch(/[\u2013\u2014]/);
    expect(auditPackReadme([], {})).toContain('None in this range.');
    expect(Object.keys(auditPack(rows, meta)).sort()).toEqual(['README.md', 'records.csv', 'records.json']);
    expect(JSON.parse(auditPack(rows, meta)['records.json']).count).toBe(4);
  });
});
