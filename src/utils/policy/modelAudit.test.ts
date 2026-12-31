import { describe, it, expect } from 'vitest';
import { modelAuditEnv, modelAuditArgs, parseModelAuditJson, readModelAuditReport, hubCacheDir, hubRepoFolder, MODEL_ARTIFACT, type ModelAuditTarget } from './modelAudit';

const T: ModelAuditTarget[] = [
  { path: '/repo/weights/model.pkl', file: 'weights/model.pkl' },
  { path: '/cache/blobs/abc', file: 'pytorch_model.bin', model: 'org/m', at: 'a'.repeat(40) },
];

describe('the child environment', () => {
  it('never carries an OpenAI credential and turns telemetry off', () => {
    const env = modelAuditEnv({ PATH: '/bin', HOME: '/h', OPENAI_API_KEY: 'sk-x', OPENAI_BASE_URL: 'u', AZURE_OPENAI_API_KEY: 'k', MODELAUDIT_TRIAGE_MODEL: 'm', HF_TOKEN: 'hf' });
    expect(env.OPENAI_API_KEY).toBeUndefined();
    expect(env.OPENAI_BASE_URL).toBeUndefined();
    expect(env.AZURE_OPENAI_API_KEY).toBeUndefined();
    expect(env.MODELAUDIT_TRIAGE_MODEL).toBeUndefined();
    expect(env).toMatchObject({ PATH: '/bin', HOME: '/h', HF_TOKEN: 'hf', PROMPTFOO_DISABLE_TELEMETRY: '1', NO_ANALYTICS: '1' });
  });
  it('passes --no-triage and JSON output, and the paths after --', () => {
    const a = modelAuditArgs(['/x/a.pkl'], { timeoutSeconds: 30 });
    expect(a).toEqual(['scan', '--format', 'json', '--no-cache', '--timeout', '30', '--no-triage', '--', '/x/a.pkl']);
    expect(modelAuditArgs(['/x'], { timeoutSeconds: 1, triageFlag: false })).not.toContain('--no-triage');
  });
});

describe('reading a report', () => {
  it('folds critical as high and warning as medium, labelled modelaudit, and drops info', () => {
    const r = readModelAuditReport({
      files_scanned: 2, success: true,
      issues: [
        { message: 'Dangerous import: os.system', severity: 'critical', location: '/repo/weights/model.pkl (pos 12)', rule_code: 'S201' },
        { message: 'Dangerous import: os.system', severity: 'critical', location: '/repo/weights/model.pkl (pos 12)', rule_code: 'S201' },
        { message: 'Suspicious global', severity: 'IssueSeverity.WARNING', location: '/cache/blobs/abc', type: 'pickle_global' },
        { message: 'License found', severity: 'info', location: '/repo/weights/model.pkl' },
      ],
    }, T);
    expect(r.findings).toHaveLength(2);
    expect(r.findings[0]).toMatchObject({ source: 'modelaudit', lane: 'security', severity: 'high', kind: 'modelaudit:S201', file: 'weights/model.pkl (pos 12)' });
    expect(r.findings[0].model).toBeUndefined();
    expect(r.findings[1]).toMatchObject({ severity: 'medium', kind: 'modelaudit:pickle_global', model: 'org/m', file: `org/m@${'a'.repeat(12)}: pytorch_model.bin` });
    expect(r.notChecked).toEqual([]);
    expect(r.filesScanned).toBe(2);
  });

  it('turns every coverage limit into a not-checked line, never a pass', () => {
    const r = readModelAuditReport({
      files_scanned: 2, success: false,
      issues: [],
      checks: [
        { name: 'pickle', status: 'passed', message: 'ok', location: '/repo/weights/model.pkl', details: { hidden_pickle_coverage: 'inconclusive' } },
        { name: 'budget', status: 'failed', message: 'x', location: '/cache/blobs/abc', details: { findings: [{ details: { analysis_incomplete: true, scan_outcome_message: 'read budget exhausted' } }] } },
        // ModelAudit's own exemption: a CVE check skipped because the runtime version is unknown here.
        { name: 'cve', status: 'skipped', message: 'x', location: '/repo/weights/model.pkl', details: { analysis_incomplete: true, runtime_version_known: false, runtime_cve_applicability: 'unknown', runtime_cve_version_gate: 'local_environment_only' } },
      ],
      file_metadata: { '/repo/weights/model.pkl': { scan_outcome: 'inconclusive', scan_outcome_reasons: ['truncated_read'] } },
    }, T);
    expect(r.findings).toEqual([]);
    expect(r.notChecked).toHaveLength(3);
    expect(r.notChecked[0]).toMatch(/weights\/model\.pkl: a pickle hidden in raw tensor bytes could not be ruled out/);
    expect(r.notChecked[1]).toMatch(/org\/m@aaaaaaaaaaaa: pytorch_model\.bin: read budget exhausted/);
    expect(r.notChecked[2]).toMatch(/truncated_read/);
  });

  it('an unsuccessful scan that names nothing, a scan of zero files, and no report are all not checked', () => {
    expect(readModelAuditReport({ success: false, issues: [], files_scanned: 2 }, T).notChecked[0]).toMatch(/unsuccessful/);
    expect(readModelAuditReport({ success: true, issues: [], files_scanned: 0 }, T).notChecked[0]).toMatch(/none of the 2 files/);
    expect(readModelAuditReport(null, T).notChecked[0]).toMatch(/no report/);
  });

  it('reads the JSON object out of stdout', () => {
    expect(parseModelAuditJson('note\n{"issues": []}\n')).toEqual({ issues: [] });
    expect(parseModelAuditJson('Error: boom')).toBeNull();
  });
});

describe('what is handed over', () => {
  it('matches weights, archives and chat templates, not code', () => {
    for (const f of ['a/model.pkl', 'x.safetensors', 'w.pt', 'm.gguf', 'tokenizer_config.json', 'chat_template.jinja', 'm.onnx']) expect(MODEL_ARTIFACT.test(f)).toBe(true);
    for (const f of ['train.py', 'config.json', 'README.md', 'serve.yaml']) expect(MODEL_ARTIFACT.test(f)).toBe(false);
  });
  it('finds the Hub cache the way huggingface_hub does', () => {
    expect(hubCacheDir({ HF_HUB_CACHE: '/c' }, '/h')).toBe('/c');
    expect(hubCacheDir({ HF_HOME: '/hf' }, '/h')).toBe('/hf/hub');
    expect(hubCacheDir({}, '/h')).toBe('/h/.cache/huggingface/hub');
    expect(hubRepoFolder('org/m')).toBe('models--org--m');
  });
});
