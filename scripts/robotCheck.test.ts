import { describe, it, expect } from 'vitest';
import { MAX_SAFETENSORS_HEADER, parseSafetensors, robotCheck, renderRobotCheckText, splitStatKey, stateFileProblem, type RobotSource } from './robotCheck';

function st(tensors: Record<string, number[]>): Uint8Array {
  const header: Record<string, unknown> = {};
  let off = 0;
  for (const [k, v] of Object.entries(tensors)) {
    header[k] = { dtype: 'F32', shape: [v.length], data_offsets: [off, off + v.length * 4] };
    off += v.length * 4;
  }
  const json = Buffer.from(JSON.stringify(header));
  const len = Buffer.alloc(8);
  len.writeBigUInt64LE(BigInt(json.length));
  const data = Buffer.alloc(off);
  let at = 0;
  for (const v of Object.values(tensors)) for (const x of v) { data.writeFloatLE(x, at); at += 4; }
  return new Uint8Array(Buffer.concat([len, json, data]));
}

const enc = (o: unknown) => new TextEncoder().encode(JSON.stringify(o));
const MEAN = [0.1, -0.2, 0.3];
const STD = [1, 2, 0.5];

function pipeline(kind: 'normalizer_processor' | 'unnormalizer_processor', mode: string, stateFile?: string) {
  return { steps: [{ registry_name: kind, config: { norm_map: { VISUAL: 'IDENTITY', STATE: mode, ACTION: mode } }, ...(stateFile ? { state_file: stateFile } : {}) }] };
}

function source(over: Partial<Record<string, Uint8Array | null>> = {}, dataset?: unknown): RobotSource {
  const base: Record<string, Uint8Array | null> = {
    'config.json': enc({ type: 'smolvla', input_features: { 'observation.state': { type: 'STATE', shape: [3] } }, output_features: { action: { type: 'ACTION', shape: [3] } } }),
    'policy_preprocessor.json': enc(pipeline('normalizer_processor', 'MEAN_STD', 'pre.safetensors')),
    'policy_postprocessor.json': enc(pipeline('unnormalizer_processor', 'MEAN_STD', 'post.safetensors')),
    'pre.safetensors': st({ 'action.mean': MEAN, 'action.std': STD, 'observation.state.mean': MEAN, 'observation.state.std': STD }),
    'post.safetensors': st({ 'action.mean': MEAN, 'action.std': STD }),
    'train_config.json': enc({ dataset: { repo_id: 'me/data', revision: null } }),
  };
  const files = { ...base, ...over };
  return {
    label: 'fixture',
    revision: null,
    files: Object.keys(files).filter((k) => files[k] !== undefined),
    read: async (n) => files[n] ?? null,
    datasetStats: async () => dataset ?? { action: { mean: MEAN, std: STD } },
  };
}

const ids = async (s: RobotSource) => (await robotCheck(s)).findings.map((f) => f.id);

describe('parseSafetensors / splitStatKey', () => {
  it('reads F32 vectors back', () => {
    const t = parseSafetensors(st({ 'a.mean': [1.5, -2] }));
    expect(Array.from(t.get('a.mean')!.values)).toEqual([1.5, -2]);
  });
  it('splits multi-embodiment keys', () => {
    expect(splitStatKey('so100-blue.buffer.action.mean')).toEqual({ prefix: 'so100-blue', feature: 'action', stat: 'mean' });
    expect(splitStatKey('observation.state.std')).toEqual({ prefix: '', feature: 'observation.state', stat: 'std' });
  });
});

describe('robotCheck', () => {
  it('passes a consistent checkpoint whose stats match its dataset', async () => {
    const r = await robotCheck(source());
    expect(r.verdict).toBe('pass');
    expect(r.findings).toEqual([]);
    expect(r.dataset).toBe('me/data');
  });

  it('blocks when the postprocessor unnormalizes with different statistics than training normalized with', async () => {
    const r = await robotCheck(source({ 'post.safetensors': st({ 'action.mean': [0.1, -0.2, 0.9], 'action.std': STD }) }, { action: { mean: [0.1, -0.2, 0.9], std: STD } }));
    expect(r.verdict).toBe('block');
    expect(r.findings.map((f) => f.id)).toContain('pre-post-stats');
  });

  it('does not read a count stored with a different shape on each side as a disagreement', async () => {
    const pre = st({ 'action.mean': MEAN, 'action.std': STD, 'action.count': [500], 'observation.state.mean': MEAN, 'observation.state.std': STD });
    const post = st({ 'action.mean': MEAN, 'action.std': STD, 'action.count': [500, 500] });
    expect(await ids(source({ 'pre.safetensors': pre, 'post.safetensors': post }))).toEqual([]);
  });

  it('blocks a pipeline that normalizes with no statistics file (the base-checkpoint shape)', async () => {
    const s = source({
      'policy_preprocessor.json': enc(pipeline('normalizer_processor', 'QUANTILES')),
      'policy_postprocessor.json': enc(pipeline('unnormalizer_processor', 'QUANTILES')),
    });
    expect(await ids(s)).toEqual(['pre-no-stats', 'post-no-stats']);
  });

  it('blocks a referenced statistics file that is not in the checkpoint', async () => {
    expect(await ids(source({ 'post.safetensors': undefined }))).toContain('post-stats-missing');
  });

  it('blocks a mode whose statistics are absent', async () => {
    const s = source({
      'policy_preprocessor.json': enc(pipeline('normalizer_processor', 'QUANTILES', 'pre.safetensors')),
      'policy_postprocessor.json': enc(pipeline('unnormalizer_processor', 'QUANTILES', 'post.safetensors')),
    });
    expect(await ids(s)).toEqual(['pre-mode-stats', 'pre-mode-stats', 'post-mode-stats']);
  });

  it('blocks an action dimension that disagrees with config.json, and ignores count', async () => {
    const both = st({ 'action.mean': [0, 0], 'action.std': [1, 1], 'action.count': [500], 'observation.state.mean': MEAN, 'observation.state.std': STD });
    const r = await ids(source({ 'pre.safetensors': both, 'post.safetensors': both }));
    expect(r).toEqual(expect.arrayContaining(['pre-action-dim', 'post-action-dim']));
  });

  it('blocks non-finite statistics', async () => {
    const bad = st({ 'action.mean': MEAN, 'action.std': [1, Infinity, 1] });
    expect(await ids(source({ 'post.safetensors': bad }))).toContain('post-nonfinite');
  });

  it('blocks statistics stored only under prefixed keys, which the runtime never looks up', async () => {
    // smolvla_base's layout: `so100.buffer.action.mean` splits at the last dot into "so100.buffer.action".
    const multi = st({ 'so100.buffer.action.mean': MEAN, 'so100.buffer.action.std': STD, 'so100-red.buffer.action.mean': MEAN, 'so100-red.buffer.action.std': STD });
    const r = await robotCheck(source({ 'post.safetensors': multi }));
    expect(r.findings.map((f) => f.id)).toEqual(['post-action-stats-unused']);
    expect(r.findings[0].message).toMatch(/so100\.buffer\.action/);
    expect(r.verdict).toBe('block');
  });

  it('blocks a preprocessor that normalizes the state with no state statistics', async () => {
    expect(await ids(source({ 'pre.safetensors': st({ 'action.mean': MEAN, 'action.std': STD }) }))).toEqual(['pre-state-stats-unused']);
  });

  it('reads state keys from config.json, so a policy with another state key is not blocked for lacking observation.state', async () => {
    const s = source({
      'config.json': enc({ type: 'act', input_features: { 'observation.environment_state': { type: 'STATE', shape: [3] } }, output_features: { action: { type: 'ACTION', shape: [3] } } }),
      'pre.safetensors': st({ 'action.mean': MEAN, 'action.std': STD, 'observation.environment_state.mean': MEAN, 'observation.environment_state.std': STD }),
    });
    expect(await ids(s)).toEqual([]);
  });

  it('warns, not blocks, on a camera key declared as STATE with no statistics', async () => {
    const s = source({
      'config.json': enc({ type: 'pi05', input_features: { 'observation.state': { type: 'STATE', shape: [3] }, 'observation.images.base_0_rgb': { type: 'STATE', shape: [3, 224, 224] } }, output_features: { action: { type: 'ACTION', shape: [3] } } }),
    });
    expect(await ids(s)).toEqual(['pre-state-key-is-camera']);
  });

  it('warns rather than blocks when the statistics are padded to max_action_dim', async () => {
    const pad = st({ 'action.mean': [...MEAN, 0, 0], 'action.std': [...STD, 1, 1], 'observation.state.mean': MEAN, 'observation.state.std': STD });
    const s = source({
      'config.json': enc({ type: 'evo1', max_action_dim: 5, input_features: { 'observation.state': { type: 'STATE', shape: [3] } }, output_features: { action: { type: 'ACTION', shape: [3] } } }),
      'pre.safetensors': pad, 'post.safetensors': pad,
    }, { action: { mean: [...MEAN, 0, 0], std: [...STD, 1, 1] } });
    const r = await robotCheck(s);
    expect(r.findings.map((f) => f.id)).toEqual(['pre-action-dim-padded', 'post-action-dim-padded']);
    expect(r.verdict).toBe('warn');
  });

  it('warns when the checkpoint statistics drift from the dataset it names', async () => {
    const r = await robotCheck(source({}, { action: { mean: [0.1, -0.2, 0.4], std: STD } }));
    expect(r.findings.map((f) => f.id)).toEqual(['dataset-stats']);
    expect(r.verdict).toBe('warn');
  });

  it('notes a joint with no spread in training', async () => {
    const flat = st({ 'action.mean': MEAN, 'action.std': [1, 0, 1] });
    const preFlat = st({ 'action.mean': MEAN, 'action.std': [1, 0, 1], 'observation.state.mean': MEAN, 'observation.state.std': STD });
    const r = await robotCheck(source({ 'pre.safetensors': preFlat, 'post.safetensors': flat }, { action: { mean: MEAN, std: [1, 0, 1] } }));
    expect(r.findings.map((f) => [f.id, f.severity])).toEqual([['pre-action-flat-dims', 'info'], ['post-action-flat-dims', 'info']]);
    expect(r.verdict).toBe('pass');
  });

  it('warns on the legacy format rather than reading stats it cannot see', async () => {
    const r = await robotCheck(source({ 'policy_preprocessor.json': undefined, 'policy_postprocessor.json': undefined }));
    expect(r.format).toBe('legacy');
    expect(r.findings.map((f) => f.id)).toEqual(['legacy-format']);
  });

  it('never passes what it could not read', async () => {
    const s = source();
    const read = s.read;
    s.read = async (n) => (n === 'post.safetensors' ? null : read(n));
    const r = await robotCheck(s);
    expect(r.verdict).toBe('incomplete');
    expect(r.unread[0]).toMatch(/post\.safetensors/);
    expect(renderRobotCheckText(r)).toMatch(/not a pass/);
  });

  it('is incomplete when the dataset stats cannot be read', async () => {
    const s = source();
    s.datasetStats = async () => null;
    expect((await robotCheck(s)).verdict).toBe('incomplete');
  });
});

describe('a checkpoint is untrusted input', () => {
  const raw = (header: unknown, data = 0) => {
    const json = Buffer.from(JSON.stringify(header));
    const len = Buffer.alloc(8);
    len.writeBigUInt64LE(BigInt(json.length));
    return new Uint8Array(Buffer.concat([len, json, Buffer.alloc(data)]));
  };

  it('refuses a header over the safetensors limit before decoding it', () => {
    const b = new Uint8Array(16);
    new DataView(b.buffer).setBigUint64(0, BigInt(MAX_SAFETENSORS_HEADER) + 1n, true);
    expect(() => parseSafetensors(b)).toThrow(/over the .*limit/);
  });

  it('refuses offsets outside the file, a byte count that does not fit the shape, and a non-object header', () => {
    expect(() => parseSafetensors(raw({ a: { dtype: 'F32', shape: [3], data_offsets: [0, 12] } }, 8))).toThrow(/outside the file/);
    expect(() => parseSafetensors(raw({ a: { dtype: 'F32', shape: [3], data_offsets: [0, 8] } }, 8))).toThrow(/8 bytes for 3/);
    expect(() => parseSafetensors(raw({ a: { dtype: 'F32', shape: [1e12], data_offsets: [0, 4] } }, 4))).toThrow(/bytes for/);
    expect(() => parseSafetensors(raw({ a: { dtype: 'F32', shape: [-1], data_offsets: [0, 4] } }, 4))).toThrow(/malformed shape/);
    expect(() => parseSafetensors(raw([1, 2]))).toThrow(/not an object/);
  });

  it('names a state_file that reaches outside the checkpoint', () => {
    expect(stateFileProblem('stats/post.safetensors')).toBeNull();
    expect(stateFileProblem('post.safetensors')).toBeNull();
    expect(stateFileProblem('/etc/stats.safetensors')).toMatch(/absolute/);
    expect(stateFileProblem('C:/stats.safetensors')).toMatch(/absolute/);
    expect(stateFileProblem('../other/post.safetensors')).toMatch(/\.\./);
    expect(stateFileProblem('a\\b.safetensors')).toMatch(/backslash/);
  });

  it('blocks an unsafe state_file without reading it', async () => {
    const s = source({ 'policy_postprocessor.json': enc(pipeline('unnormalizer_processor', 'MEAN_STD', '../../post.safetensors')) });
    const read = s.read;
    const asked: string[] = [];
    s.read = async (n) => { asked.push(n); return read(n); };
    const r = await robotCheck(s);
    expect(r.findings.map((f) => f.id)).toContain('post-state-file-unsafe');
    expect(r.verdict).toBe('block');
    expect(asked).not.toContain('../../post.safetensors');
  });

  it('does not crash on a pipeline whose steps is not a list', async () => {
    const r = await robotCheck(source({ 'policy_postprocessor.json': enc({ steps: 'nope' }) }));
    expect(r.verdict).not.toBe('pass');
  });
});

describe('normalization steps this check does not read', () => {
  const postWith = (steps: unknown[]) => source({ 'policy_postprocessor.json': enc({ steps }) });

  it('blocks a postprocessor with no unnormalize step when the preprocessor normalizes actions', async () => {
    const r = await robotCheck(postWith([{ registry_name: 'device_processor' }]));
    expect(r.findings.map((f) => f.id)).toContain('post-no-unnormalizer');
    expect(r.verdict).toBe('block');
  });

  it('warns, never passes, on a policy-specific unnormalizer it cannot model', async () => {
    const r = await robotCheck(postWith([{ registry_name: 'molmoact2_masked_unnormalizer', state_file: 'x.safetensors' }, { registry_name: 'device_processor' }]));
    expect(r.findings.map((f) => f.id)).toEqual(['post-normalizer-not-modelled']);
    expect(r.verdict).toBe('warn');
  });

  it('warns when neither pipeline normalizes anything (a reward model, or normalization inside the model)', async () => {
    const r = await robotCheck(source({
      'policy_preprocessor.json': enc({ steps: [{ registry_name: 'device_processor' }] }),
      'policy_postprocessor.json': enc({ steps: [{ registry_name: 'device_processor' }] }),
    }));
    expect(r.findings.map((f) => f.id)).toEqual(['no-normalizer-step']);
    expect(r.verdict).toBe('warn');
  });

  it('blocks a postprocessor that leaves ACTION as IDENTITY while the preprocessor normalizes it', async () => {
    const post = { steps: [{ registry_name: 'unnormalizer_processor', config: { norm_map: { ACTION: 'IDENTITY' } } }] };
    const r = await robotCheck(source({ 'policy_postprocessor.json': enc(post), 'post.safetensors': undefined }));
    expect(r.findings.map((f) => f.id)).toContain('pre-post-mode');
  });
});
