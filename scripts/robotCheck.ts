/**
 * `neurarch robot-check <hf-id | dir>`: will a LeRobot policy checkpoint act
 * the way it was trained to, as far as its files can say.
 *
 * A policy's weights output normalized actions. What the robot executes is
 * those numbers after the postprocessor unnormalizes them with statistics that
 * live outside the weights (LeRobot moved them out in PR #1452). So the same
 * weights can drive a different robot: swap the statistics and every action
 * shifts, with nothing in the weights to show it (arXiv 2606.03724 measures
 * LIBERO-Goal falling from 28/28 to 2/28 under one such swap).
 *
 * Every check here reads files: config.json, the two processor pipelines, the
 * statistics they point at, and optionally the training dataset's
 * meta/stats.json. It runs no model and says nothing about whether the policy
 * is any good at its task. A file it could not read is reported as unread and
 * the verdict is `incomplete`, never `pass`.
 */

export type Severity = 'block' | 'warn' | 'info';
export interface RobotFinding { id: string; severity: Severity; message: string }

/** Where the files come from: a Hub repo at one commit, or a local directory. */
export interface RobotSource {
  label: string;
  /** The commit the files were read at, when the source has one. */
  revision: string | null;
  files: string[];
  read(name: string): Promise<Uint8Array | null>;
  /** The training dataset's meta/stats.json, when the source can fetch it. */
  datasetStats?(repoId: string, revision: string | null): Promise<unknown | null>;
}

export interface RobotCheckReport {
  source: string;
  revision: string | null;
  policyType: string | null;
  format: 'processor' | 'legacy' | 'unknown';
  actionDim: number | null;
  dataset: string | null;
  verdict: 'pass' | 'warn' | 'block' | 'incomplete';
  findings: RobotFinding[];
  unread: string[];
}

type Tensor = { shape: number[]; values: Float64Array };

/** The safetensors library refuses a header larger than this; so do we, before decoding it. */
export const MAX_SAFETENSORS_HEADER = 100_000_000;
const DTYPE_BYTES: Record<string, number> = { F32: 4, F64: 8, BF16: 2, F16: 2, I64: 8, I32: 4 };

/**
 * Parse a whole .safetensors buffer. Statistics files are a few hundred bytes, but the file comes from
 * whoever published the checkpoint, so every length and offset is checked against the buffer before
 * anything is allocated or read.
 */
export function parseSafetensors(buf: Uint8Array): Map<string, Tensor> {
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  if (buf.byteLength < 8) throw new Error('not a safetensors file');
  const n = view.getBigUint64(0, true);
  if (n > BigInt(MAX_SAFETENSORS_HEADER)) throw new Error(`safetensors header of ${n} bytes is over the ${MAX_SAFETENSORS_HEADER}-byte limit`);
  const hn = Number(n);
  if (hn <= 0 || 8 + hn > buf.byteLength) throw new Error('not a safetensors file');
  const header = JSON.parse(new TextDecoder().decode(buf.subarray(8, 8 + hn))) as unknown;
  if (!header || typeof header !== 'object' || Array.isArray(header)) throw new Error('safetensors header is not an object');
  const out = new Map<string, Tensor>();
  const base = 8 + hn;
  const dataLen = buf.byteLength - base;
  for (const [name, raw] of Object.entries(header as Record<string, unknown>)) {
    if (name === '__metadata__') continue;
    const t = raw as { dtype?: unknown; shape?: unknown; data_offsets?: unknown };
    const size = typeof t?.dtype === 'string' ? DTYPE_BYTES[t.dtype] : undefined;
    if (!size) throw new Error(`${name}: dtype ${String(t?.dtype)} not read`);
    const shape = t.shape;
    if (!Array.isArray(shape) || !shape.every((x) => Number.isSafeInteger(x) && x >= 0)) throw new Error(`${name}: malformed shape`);
    const offs = t.data_offsets;
    if (!Array.isArray(offs) || offs.length !== 2 || !offs.every((x) => Number.isSafeInteger(x))) throw new Error(`${name}: malformed data_offsets`);
    const [s, e] = offs as [number, number];
    if (s < 0 || e < s || e > dataLen) throw new Error(`${name}: data_offsets [${s}, ${e}] fall outside the file`);
    const count = (shape as number[]).reduce((p, x) => p * x, 1);
    if (count * size !== e - s) throw new Error(`${name}: ${e - s} bytes for ${count} ${t.dtype as string} values`);
    const at = base + s;
    const values = new Float64Array(count);
    for (let i = 0; i < count; i++) {
      switch (t.dtype) {
        case 'F32': values[i] = view.getFloat32(at + i * 4, true); break;
        case 'F64': values[i] = view.getFloat64(at + i * 8, true); break;
        case 'BF16': {
          const b = new DataView(new ArrayBuffer(4));
          b.setUint32(0, view.getUint16(at + i * 2, true) << 16, true);
          values[i] = b.getFloat32(0, true);
          break;
        }
        case 'F16': values[i] = f16(view.getUint16(at + i * 2, true)); break;
        case 'I64': values[i] = Number(view.getBigInt64(at + i * 8, true)); break;
        case 'I32': values[i] = view.getInt32(at + i * 4, true); break;
      }
    }
    out.set(name, { shape: shape as number[], values });
  }
  return out;
}

/**
 * Why a `state_file` value could reach outside the checkpoint, or null when it cannot. LeRobot joins it
 * onto the checkpoint directory (`base_path / state_filename` in processor/pipeline.py) and loads it if
 * that path exists, so an absolute path or a `..` segment loads statistics from whatever is at that
 * path on the machine running the policy.
 */
export function stateFileProblem(name: string): string | null {
  if (!name.trim()) return 'is empty';
  if (name.includes('\\')) return 'contains a backslash';
  if (name.startsWith('/') || /^[A-Za-z]:/.test(name)) return 'is an absolute path';
  if (name.split('/').some((p) => p === '..')) return 'climbs out of the checkpoint with ".."';
  return null;
}

function f16(h: number): number {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0) return s * 2 ** -14 * (m / 1024);
  if (e === 31) return m ? NaN : s * Infinity;
  return s * 2 ** (e - 15) * (1 + m / 1024);
}

/** `so100.buffer.action.mean` -> prefix `so100`, feature `action`, stat `mean`. */
export function splitStatKey(k: string): { prefix: string; feature: string; stat: string } {
  const p = k.split('.');
  const stat = p.pop()!;
  const i = p.indexOf('buffer');
  if (i >= 0) return { prefix: p.slice(0, i).join('.'), feature: p.slice(i + 1).join('.'), stat };
  return { prefix: '', feature: p.join('.'), stat };
}

/** The statistics each normalization mode reads. A mode whose pair is absent cannot run as configured. */
export const MODE_STATS: Record<string, string[]> = {
  MEAN_STD: ['mean', 'std'],
  MIN_MAX: ['min', 'max'],
  QUANTILES: ['q01', 'q99'],
  QUANTILE10: ['q10', 'q90'],
};

const NON_VECTOR_STATS = new Set(['count']);
const DATASET_TOLERANCE = 0.01; // in units of the dataset's own std for that dimension

interface Step { registry_name?: string; config?: { norm_map?: Record<string, string> }; state_file?: string }

function parseJsonBytes(buf: Uint8Array | null): any {
  if (!buf) return null;
  return JSON.parse(new TextDecoder().decode(buf));
}

function maxAbsDiff(a: Float64Array, b: Float64Array): number {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}

const fmtNum = (x: number) => (Math.abs(x) >= 0.01 || x === 0 ? x.toFixed(3) : x.toExponential(2));

export async function robotCheck(src: RobotSource): Promise<RobotCheckReport> {
  const findings: RobotFinding[] = [];
  const unread: string[] = [];
  const add = (id: string, severity: Severity, message: string) => findings.push({ id, severity, message });
  const files = new Set(src.files);
  const report: RobotCheckReport = {
    source: src.label, revision: src.revision, policyType: null, format: 'unknown',
    actionDim: null, dataset: null, verdict: 'incomplete', findings, unread,
  };

  let cfg: any = null;
  try { cfg = parseJsonBytes(await src.read('config.json')); } catch (e) { unread.push(`config.json: ${String(e)}`); }
  if (!cfg) {
    if (!unread.length) unread.push('config.json: not found');
    return finalize(report);
  }
  report.policyType = typeof cfg.type === 'string' ? cfg.type : null;
  const actShape = cfg?.output_features?.action?.shape;
  report.actionDim = Array.isArray(actShape) && typeof actShape.at(-1) === 'number' ? actShape.at(-1) : null;

  const pipelines: Record<'pre' | 'post', { steps: Step[] } | null> = { pre: null, post: null };
  for (const side of ['pre', 'post'] as const) {
    const name = `policy_${side}processor.json`;
    if (!files.has(name)) continue;
    try { pipelines[side] = parseJsonBytes(await src.read(name)); } catch (e) { unread.push(`${name}: ${String(e)}`); }
    if (!pipelines[side] && !unread.some((u) => u.startsWith(name))) unread.push(`${name}: listed but not readable`);
  }

  if (!files.has('policy_preprocessor.json') && !files.has('policy_postprocessor.json')) {
    report.format = 'legacy';
    add('legacy-format', 'warn',
      'No processor pipelines: this checkpoint predates LeRobot\'s processor format, so its normalization statistics are inside model.safetensors. LeRobot 0.6 and later need it migrated before evaluation, deployment or warm-start training; compare the migrated checkpoint\'s unnormalized actions against the original on the same observation before trusting it.');
    return finalize(report);
  }
  report.format = 'processor';
  if (!files.has('policy_postprocessor.json')) {
    add('no-postprocessor', 'warn', 'There is a preprocessor but no policy_postprocessor.json, so nothing in this checkpoint says how its outputs become robot actions. Expected for a value or reward model; for a policy you will run, the actions would reach the robot unnormalized.');
  }

  // The runtime's own lookup (lerobot/processor/normalize_processor.py): each key splits at its LAST
  // dot into feature and statistic, and a feature with no entry passes through unchanged, silently.
  const stats: Partial<Record<'pre' | 'post', { mode: string | undefined; byFeature: Map<string, Map<string, Tensor>> }>> = {};
  const standardSteps: Partial<Record<'pre' | 'post', Step>> = {};
  const customSteps: Partial<Record<'pre' | 'post', string[]>> = {};
  for (const side of ['pre', 'post'] as const) {
    const p = pipelines[side];
    if (!p) continue;
    const want = side === 'pre' ? 'normalizer_processor' : 'unnormalizer_processor';
    const steps = (Array.isArray(p.steps) ? p.steps : []) as Step[];
    const step = steps.find((s) => s?.registry_name === want);
    const where = side === 'pre' ? 'preprocessor' : 'postprocessor';
    if (!step) {
      // A policy-specific step (GR00T, MolmoAct2, G05 ship their own) does the job with logic this check does not model.
      const custom = steps.map((s) => s?.registry_name).filter((n): n is string => typeof n === 'string' && /normaliz/i.test(n));
      if (custom.length) {
        add(`${side}-normalizer-not-modelled`, 'warn', `The ${where} ${side === 'pre' ? 'normalizes' : 'unnormalizes'} with ${custom.map((n) => `"${n}"`).join(', ')}, a policy-specific step robot-check does not model, so its statistics were not checked. Check that step's state file against the training dataset before a rollout.`);
        customSteps[side] = custom;
      }
      continue;
    }
    standardSteps[side] = step;
    const map = step.config?.norm_map ?? {};
    // The postprocessor only ever sees actions; the preprocessor sees the state and, in training, the action.
    // State keys are whatever config.json declares as STATE (a policy may have none, or several).
    // The runtime iterates the step's own `features` (falling back to config.json's input_features).
    const declared = step.config && (step.config as { features?: Record<string, { type?: string }> }).features;
    const stateKeys = Object.entries((declared && Object.keys(declared).length ? declared : cfg.input_features ?? {}) as Record<string, { type?: string }>)
      .filter(([, f]) => f?.type === 'STATE').map(([k]) => k);
    const targets: Array<readonly [string, string]> = [
      ['ACTION', 'action'] as const,
      ...stateKeys.map((k) => ['STATE', k] as const),
    ].filter(([type]) => map[type] && map[type] !== 'IDENTITY' && (side === 'pre' || type === 'ACTION'));
    const passThrough = (type: string) => (type === 'ACTION'
      ? (side === 'post' ? 'the robot would receive the policy\'s normalized output as if it were joint commands' : 'training targets would be raw joint values')
      : 'the policy would receive raw joint values where it was trained on normalized ones');
    if (!step.state_file) {
      if (targets.length) {
        const types = [...new Set(targets.map(([t]) => t))];
        add(`${side}-no-stats`, 'block',
          `The ${where} normalizes ${types.join(' and ')} with ${types.map((t) => map[t]).join('/')} but points at no statistics file. LeRobot passes a tensor through unchanged when it has no statistics for it, so ${passThrough(targets[0][0])}. A base checkpoint ships this way on purpose (the statistics come from the dataset you fine-tune on); a policy you are about to run cannot.`);
      }
      continue;
    }
    if (typeof step.state_file !== 'string') {
      add(`${side}-state-file-unsafe`, 'block', `The ${where}'s state_file is not a file name (${JSON.stringify(step.state_file)}).`);
      continue;
    }
    const unsafe = stateFileProblem(step.state_file);
    if (unsafe) {
      add(`${side}-state-file-unsafe`, 'block', `The ${where}'s state_file "${step.state_file}" ${unsafe}. LeRobot joins it onto the checkpoint directory and loads whatever file is at that path on the machine running the policy, so the statistics would come from outside this checkpoint. Not read.`);
      continue;
    }
    if (!files.has(step.state_file)) {
      add(`${side}-stats-missing`, 'block', `The ${where} reads ${step.state_file}, which is not in this checkpoint; LeRobot fails to load the pipeline.`);
      continue;
    }
    let t: Map<string, Tensor>;
    try {
      const b = await src.read(step.state_file);
      if (!b) { unread.push(`${step.state_file}: listed but not readable`); continue; }
      t = parseSafetensors(b);
    } catch (e) { unread.push(`${step.state_file}: ${String(e)}`); continue; }

    const byFeature = new Map<string, Map<string, Tensor>>();
    for (const [k, v] of t) {
      const cut = k.lastIndexOf('.');
      const feature = cut < 0 ? k : k.slice(0, cut);
      const stat = cut < 0 ? '' : k.slice(cut + 1);
      if (!byFeature.has(feature)) byFeature.set(feature, new Map());
      byFeature.get(feature)!.set(stat, v);
      if (v.values.some((x) => !Number.isFinite(x))) add(`${side}-nonfinite`, 'block', `${step.state_file}: ${k} holds a NaN or infinite value; everything normalized through it is undefined.`);
    }
    stats[side] = { mode: map.ACTION, byFeature };

    for (const [type, key] of targets) {
      const mode = map[type];
      const g = byFeature.get(key);
      const what = type === 'ACTION' ? 'action' : 'state';
      if (!g && type === 'STATE' && key.includes('.images.')) {
        add(`${side}-state-key-is-camera`, 'warn', `"${key}" is declared as STATE but named like a camera, and has no statistics. If the robot sends that key it reaches the policy unnormalized; if it does not, the entry is stale configuration.`);
        continue;
      }
      if (!g) {
        const near = [...byFeature.keys()].filter((f) => f.endsWith(`.${key}`) || f.endsWith(key));
        add(`${side}-${what}-stats-unused`, 'block', near.length
          ? `${step.state_file} holds ${what} statistics only under ${near.map((n) => `"${n}"`).join(', ')}. LeRobot looks them up under "${key}" and passes the tensor through unchanged when that key is absent, so these statistics are never applied: ${passThrough(type)}.`
          : `The ${where} normalizes ${type} with ${mode}, but ${step.state_file} has no "${key}" statistics. LeRobot passes the tensor through unchanged, so ${passThrough(type)}.`);
        continue;
      }
      const need = MODE_STATS[mode];
      if (need && !need.every((x) => g.has(x))) {
        add(`${side}-mode-stats`, 'block', `The ${where} uses ${mode} for ${type}, which reads ${need.join('/')}, but "${key}" holds ${[...g.keys()].sort().join('/')}; LeRobot raises at the first step.`);
        continue;
      }
      if (type === 'ACTION' && report.actionDim != null) {
        const v = need ? g.get(need[0])! : [...g.values()].find((x) => x.shape.length === 1);
        const n = v?.shape.length === 1 ? v.shape[0] : null;
        const padded = typeof cfg.max_action_dim === 'number' && n === cfg.max_action_dim;
        if (n != null && n !== report.actionDim) {
          if (padded) add(`${side}-action-dim-padded`, 'warn', `The action statistics have ${n} dimensions, this policy's max_action_dim, while config.json says it outputs ${report.actionDim}. Correct only if this policy's ${where} pads or truncates before it ${side === 'pre' ? 'normalizes' : 'unnormalizes'}; check that against the policy's code.`);
          else add(`${side}-action-dim`, 'block', `The action statistics have ${n} dimensions; config.json says the policy outputs ${report.actionDim}. LeRobot raises a size mismatch on the first action, so this fails at startup rather than silently.`);
        }
      }
      if (need) {
        const [lo, hi] = need.map((x) => g.get(x)!.values);
        const flat: number[] = [];
        for (let i = 0; i < lo.length; i++) if ((mode === 'MEAN_STD' ? hi[i] : hi[i] - lo[i]) < 1e-6) flat.push(i);
        if (flat.length) add(`${side}-${what}-flat-dims`, 'info', `${what} dimension${flat.length > 1 ? 's' : ''} ${flat.join(', ')} had no spread in the training data (${mode}). Fine for a padded or unused joint; on a joint the robot moves, the policy never saw it move.`);
      }
    }
  }

  // A pipeline set that normalizes nothing this check reads must not come out as a pass about normalization.
  const preActionMode = standardSteps.pre?.config?.norm_map?.ACTION;
  if (pipelines.post && !standardSteps.post && !customSteps.post && preActionMode && preActionMode !== 'IDENTITY') {
    add('post-no-unnormalizer', 'block', `The preprocessor normalizes ACTION with ${preActionMode}, but the postprocessor has no step that unnormalizes it, so the robot would receive the policy's normalized output as if it were joint commands.`);
  } else if (!standardSteps.pre && !standardSteps.post && !customSteps.pre && !customSteps.post && (pipelines.pre || pipelines.post)) {
    add('no-normalizer-step', 'warn', 'Neither processor pipeline has a normalization step, so nothing about normalization was checked. Expected for a reward or value model, or for a policy that normalizes inside the model; for any other policy, its actions reach the robot as the model emits them.');
  }

  const preA = stats.pre?.byFeature.get('action');
  const postA = stats.post?.byFeature.get('action');
  const postActionMode = standardSteps.post?.config?.norm_map?.ACTION;
  if (standardSteps.pre && standardSteps.post && preActionMode && preActionMode !== 'IDENTITY' && postActionMode !== preActionMode) {
    add('pre-post-mode', 'block', `The preprocessor normalizes ACTION with ${preActionMode} and the postprocessor unnormalizes it with ${postActionMode ?? 'nothing (no ACTION entry)'}; the two must be inverse.`);
  }
  if (stats.pre && stats.post && preA && postA) {
    for (const [stat, a] of preA) {
      const b = postA.get(stat);
      if (!b || NON_VECTOR_STATS.has(stat)) continue;
      if (a.values.length !== b.values.length || maxAbsDiff(a.values, b.values) > 1e-6 * (1 + Math.max(...Array.from(a.values, Math.abs)))) {
        add('pre-post-stats', 'block', `action.${stat} differs between the preprocessor and the postprocessor${a.values.length === b.values.length ? ` (largest gap ${fmtNum(maxAbsDiff(a.values, b.values))})` : ' (different lengths)'}. Training normalized with one set and deployment would unnormalize with the other.`);
      }
    }
  }

  // The dataset the policy says it trained on, at the revision it names (main when it names none).
  if (files.has('train_config.json') && postA && src.datasetStats) {
    let tc: any = null;
    try { tc = parseJsonBytes(await src.read('train_config.json')); } catch (e) { unread.push(`train_config.json: ${String(e)}`); }
    const rid = tc?.dataset?.repo_id;
    if (typeof rid === 'string' && rid && !rid.includes(',') && !rid.startsWith('[')) {
      report.dataset = rid;
      const rev: string | null = tc?.dataset?.revision ?? null;
      let ds: any = null;
      let err = '';
      try { ds = await src.datasetStats(rid, rev); } catch (e) { err = String(e); }
      const a = ds?.action;
      if (!ds) unread.push(`${rid} meta/stats.json: ${err || 'not found'} (a private or deleted dataset; --no-dataset skips this comparison)`);
      else if (a) {
        const std = Array.isArray(a.std) ? (a.std as number[]).flat() : null;
        let worst = 0; let worstKey = ''; let compared = 0;
        for (const [stat, v] of postA) {
          if (NON_VECTOR_STATS.has(stat) || !Array.isArray(a[stat])) continue;
          const d = (a[stat] as number[]).flat();
          if (d.length !== v.values.length) continue;
          compared++;
          for (let i = 0; i < d.length; i++) {
            const scale = Math.max(std && std.length === d.length ? Math.abs(std[i]) : Math.abs(d[i]), 1e-6);
            const rel = Math.abs(v.values[i] - d[i]) / scale;
            if (rel > worst) { worst = rel; worstKey = `action.${stat}[${i}]`; }
          }
        }
        if (compared && worst > DATASET_TOLERANCE) {
          add('dataset-stats', 'warn',
            `The postprocessor's action statistics do not match ${rid}${rev ? `@${rev}` : ' (main)'} meta/stats.json: largest gap ${fmtNum(worst)} of that dimension's std, at ${worstKey}. Either the dataset changed after training (train_config.json pins ${rev ? 'a revision' : 'no revision'}) or the checkpoint was trained on different data than it names.`);
        }
      }
    }
  }
  return finalize(report);
}

function finalize(r: RobotCheckReport): RobotCheckReport {
  if (r.findings.some((f) => f.severity === 'block')) r.verdict = 'block';
  else if (r.unread.length) r.verdict = 'incomplete';
  else if (r.findings.some((f) => f.severity === 'warn')) r.verdict = 'warn';
  else r.verdict = 'pass';
  return r;
}

export function renderRobotCheckText(r: RobotCheckReport): string {
  const head = {
    pass: 'PASS: the files agree with each other on how actions are normalized',
    warn: 'WARN: nothing blocks, read the warnings before a rollout',
    block: 'BLOCK: as published, this checkpoint cannot drive a robot the way it was trained',
    incomplete: 'INCOMPLETE: a file could not be read, so this is not a pass',
  }[r.verdict];
  const lines = [
    `neurarch robot-check ${r.source}${r.revision ? `@${r.revision.slice(0, 12)}` : ''}`,
    `  policy ${r.policyType ?? 'unknown'}, ${r.format} format, ${r.actionDim ?? '?'}-dim actions${r.dataset ? `, trained on ${r.dataset}` : ''}`,
    '',
    head,
  ];
  for (const f of r.findings) lines.push(`  [${f.severity}] ${f.id}: ${f.message}`);
  for (const u of r.unread) lines.push(`  [unread] ${u}`);
  lines.push('', 'Reads the checkpoint\'s files only. It runs no model and says nothing about task success.');
  return lines.join('\n') + '\n';
}
