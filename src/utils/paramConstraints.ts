// Lightweight, convention-based validation for layer params.
//
// We deliberately do NOT hand-write a schema per layer type (182 of them). Param
// names are consistent across the registry (numHeads, embedDim, kernelSize,
// dropout, ...), so a single table keyed by normalized param name covers the
// vast majority of real fields. Anything without a constraint validates as-is.
//
// Cross-field constraints a single input can't express (numHeads must divide
// embedDim, GQA numHeads must divide numKVHeads) are the same rules shapeInference
// enforces at the graph level; here they give the user immediate inline feedback
// while editing, before the change hits the canvas.

export interface ParamConstraint {
  kind: 'int' | 'float';
  min?: number;
  max?: number;
  step?: number;
}

// Keyed by normalized name (lowercased, underscores stripped) so numHeads and
// num_heads resolve to the same rule.
const CONSTRAINTS: Record<string, ParamConstraint> = {
  numheads:        { kind: 'int', min: 1 },
  numkvheads:      { kind: 'int', min: 1 },
  embeddim:        { kind: 'int', min: 1 },
  hiddendim:       { kind: 'int', min: 1 },
  outfeatures:     { kind: 'int', min: 1 },
  infeatures:      { kind: 'int', min: 1 },
  numlayers:       { kind: 'int', min: 1 },
  numclasses:      { kind: 'int', min: 1 },
  numgroups:       { kind: 'int', min: 1 },
  groups:          { kind: 'int', min: 1 },
  kernelsize:      { kind: 'int', min: 1 },
  stride:          { kind: 'int', min: 1 },
  padding:         { kind: 'int', min: 0 },
  dilation:        { kind: 'int', min: 1 },
  windowsize:      { kind: 'int', min: 1 },
  patchsize:       { kind: 'int', min: 1 },
  poolsize:        { kind: 'int', min: 1 },
  rank:            { kind: 'int', min: 1 },
  // Additional unambiguous positive-integer sizes (a guard test validates every
  // layer's shipped defaults against this table, so no entry can contradict a
  // real default — see paramConstraints.registry.test.ts). Deliberately NOT
  // included: `dim` (an axis in concat/reduce, can be negative), `alpha`/`beta`/
  // `k`/`tau` (context-dependent), which would false-positive.
  dmodel:          { kind: 'int', min: 1 },
  outchannels:     { kind: 'int', min: 1 },
  inchannels:      { kind: 'int', min: 1 },
  channels:        { kind: 'int', min: 1 },
  hiddensize:      { kind: 'int', min: 1 },
  vocabsize:       { kind: 'int', min: 1 },
  numfeatures:     { kind: 'int', min: 1 },
  numactions:      { kind: 'int', min: 1 },
  numexperts:      { kind: 'int', min: 1 },
  numsharedexperts:{ kind: 'int', min: 1 },
  numquantizers:   { kind: 'int', min: 1 },
  numsamples:      { kind: 'int', min: 1 },
  numseeds:        { kind: 'int', min: 1 },
  numsegments:     { kind: 'int', min: 1 },
  latentdim:       { kind: 'int', min: 1 },
  embeddingdim:    { kind: 'int', min: 1 },
  expertdim:       { kind: 'int', min: 1 },
  ffdim:           { kind: 'int', min: 1 },
  headdim:         { kind: 'int', min: 1 },
  ropeheaddim:     { kind: 'int', min: 1 },
  codebooksize:    { kind: 'int', min: 1 },
  dstate:          { kind: 'int', min: 1 },
  maxlen:          { kind: 'int', min: 1 },
  topk:            { kind: 'int', min: 1 },
  topblocks:       { kind: 'int', min: 1 },
  numpoints:       { kind: 'int', min: 1 },
  outdim:          { kind: 'int', min: 1 },
  splineorder:     { kind: 'int', min: 1 },
  upscalefactor:   { kind: 'int', min: 1 },
  // NOT `p`: overloaded — dropout probability [0,1] in some layers, p-norm order
  // (p=2) in normalize. Use `dropout`/`dropoutRate` for the probability instead.
  expandratio:     { kind: 'float', min: 0 },
  reductionratio:  { kind: 'float', min: 0 },
  ffmult:          { kind: 'float', min: 0 },
  dropout:         { kind: 'float', min: 0, max: 1, step: 0.05 },
  dropoutrate:     { kind: 'float', min: 0, max: 1, step: 0.05 },
  momentum:        { kind: 'float', min: 0, max: 1, step: 0.01 },
  eps:             { kind: 'float', min: 0, step: 1e-6 },
  epsilon:         { kind: 'float', min: 0, step: 1e-6 },
  temperature:     { kind: 'float', min: 0, step: 0.1 },
  negativeslope:   { kind: 'float', min: 0, step: 0.01 },
  mlpratio:        { kind: 'float', min: 0, step: 0.5 },
  expansionfactor: { kind: 'float', min: 0, step: 0.5 },
};

const norm = (key: string) => key.toLowerCase().replace(/_/g, '');

export function paramConstraint(key: string): ParamConstraint | undefined {
  return CONSTRAINTS[norm(key)];
}

/** camelCase / snake_case -> Title Case ("numHeads" -> "Num Heads"). */
export function prettyParamLabel(key: string): string {
  return key
    .replace(/_/g, ' ')
    .replace(/([a-z0-9])([A-Z])/g, '$1 $2')
    .replace(/\s+/g, ' ')
    .trim()
    .split(' ')
    .map(w => (w ? w.charAt(0).toUpperCase() + w.slice(1) : w))
    .join(' ');
}

/** min/max/step for a native <input type="number">, or {} if unconstrained. */
export function numberInputAttrs(key: string): { min?: number; max?: number; step?: number } {
  const c = paramConstraint(key);
  if (!c) return {};
  return { min: c.min, max: c.max, step: c.step ?? (c.kind === 'int' ? 1 : undefined) };
}

/** Single-field validation. Returns an error message, or null if valid/unknown. */
/**
 * Params whose meaning depends on the layer, so a name-keyed table cannot
 * decide them. `p` is the dropout probability on dropout-family layers and the
 * norm order on `normalize`; excluding it wholesale (the previous behaviour)
 * meant the real dropout param was never range-checked at all, and
 * nn.Dropout(p=3.5) only fails once a GPU is already running.
 */
const TYPE_SCOPED_CONSTRAINTS: Record<string, Record<string, ParamConstraint>> = {
  p: {
    dropout:      { kind: 'float', min: 0, max: 1, step: 0.05 },
    dropout2d:    { kind: 'float', min: 0, max: 1, step: 0.05 },
    dropout3d:    { kind: 'float', min: 0, max: 1, step: 0.05 },
    alphaDropout: { kind: 'float', min: 0, max: 1, step: 0.05 },
  },
};

export function validateParamValue(key: string, value: unknown, componentType?: string): string | null {
  const scoped = componentType
    ? TYPE_SCOPED_CONSTRAINTS[key.toLowerCase()]?.[componentType]
    : undefined;
  const c = scoped ?? paramConstraint(key);
  if (!c) return null;
  if (value === '' || value === null || value === undefined) return null;
  // Array-valued params (e.g. per-side padding [t,r,b,l], FPN inChannels list)
  // are edited as lists, not scalars — the scalar range rule doesn't apply.
  if (Array.isArray(value)) return null;
  // Hyperparameter bindings ("$var") are resolved elsewhere; don't flag them.
  if (typeof value === 'string' && value.startsWith('$')) return null;
  const n = typeof value === 'number' ? value : Number(value);
  const label = prettyParamLabel(key);
  if (!Number.isFinite(n)) return `${label} must be a number`;
  if (c.kind === 'int' && !Number.isInteger(n)) return `${label} must be a whole number`;
  if (c.min !== undefined && n < c.min) return `${label} must be ≥ ${c.min}`;
  if (c.max !== undefined && n > c.max) return `${label} must be ≤ ${c.max}`;
  return null;
}

const asNum = (v: unknown): number | undefined => {
  const n = typeof v === 'number' ? v : Number(v);
  return Number.isFinite(n) ? n : undefined;
};

/**
 * Cross-field divisibility checks. Returns a map of the implicated param keys to
 * a shared message, so the inspector can flag both sides of the constraint.
 */
export function crossFieldParamIssues(params: Record<string, any>): Record<string, string> {
  const out: Record<string, string> = {};
  const heads = asNum(params.numHeads ?? params.num_heads);
  const embed = asNum(params.embedDim ?? params.embed_dim);
  if (heads && embed && embed % heads !== 0) {
    const msg = `embedDim (${embed}) must be divisible by numHeads (${heads})`;
    out.embedDim = msg;
    out.numHeads = msg;
  }
  const kv = asNum(params.numKVHeads ?? params.num_kv_heads);
  if (heads && kv && heads % kv !== 0) {
    const msg = `numHeads (${heads}) must be divisible by numKVHeads (${kv})`;
    out.numHeads = out.numHeads ?? msg;
    out.numKVHeads = msg;
  }
  return out;
}
