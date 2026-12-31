/**
 * Which parameters a layer cannot run without.
 *
 * This table lived inside MissingParamPanel, one of a long tail of panels that
 * had no entry point outside the command bar. It was not a duplicate of
 * anything: pre-flight checks shapes, cost, GPU fit and the data contract, and
 * the `param-range` guardrail only inspects what the AGENT proposes, so a layer
 * sitting on the canvas with `outFeatures` unset was reported by nobody. That
 * is a verifier gap, and the verifier is the product, so the check belongs in
 * pre-flight rather than behind a panel a stranger cannot find.
 *
 * Absent, null, empty, zero, or an all-zero array all count as missing: none of
 * them produce a layer that runs.
 *
 * INPUT-SIDE PARAMETERS ARE NOT LISTED, and this is the correction that saved
 * the check from being worthless. The table it came from required inChannels,
 * inFeatures, numFeatures and the rest, but the code generator derives every
 * one of those from the propagated input shape and treats the explicit value
 * only as an override. Requiring them reported 41 blockers on ResNet-50, a
 * model this repo generates itself and exports as working PyTorch. A verifier
 * that flags the reference implementation is one nobody reads again, so only
 * parameters that genuinely cannot be inferred are listed here, and the test
 * runs the whole prebuilt catalogue through it to keep that true.
 */
/**
 * Names the rest of the codebase already accepts for the same quantity.
 *
 * The estimator reads `vocabSize ?? numEmbeddings`, the generator reads
 * `hiddenDim || embedDim`, and the HuggingFace importer writes whichever name
 * the upstream config uses. This table required exactly one spelling, so it
 * reported a missing vocabulary size on graphs that plainly had one: ten of the
 * 36 shipped templates, and five of the six most-downloaded HuggingFace models
 * on the path the gallery advertises. Opening GPT-2 and being told the design
 * cannot run is the same self-inflicted wound the docstring above describes,
 * one synonym further out.
 *
 * A name belongs here only if the estimator or the code generator genuinely
 * reads it. This is an alias table, not a place to make the check lenient.
 */
const PARAM_ALIASES: Record<string, string[]> = {
  numEmbeddings: ['vocabSize'],
  embeddingDim: ['embedDim'],
  embedDim: ['embeddingDim', 'hiddenDim', 'dModel'],
  maxLen: ['maxPositions', 'numPositions', 'maxSeqLen'],
  hiddenSize: ['hiddenDim'],
};

export const REQUIRED_PARAMS: Partial<Record<string, string[]>> = {
  linear:             ['outFeatures'],
  conv2d:             ['outChannels', 'kernelSize'],
  conv1d:             ['outChannels', 'kernelSize'],
  conv3d:             ['outChannels', 'kernelSize'],
  depthwiseConv2d:    ['kernelSize'],
  separableConv2d:    ['outChannels', 'kernelSize'],
  transposeConv2d:    ['outChannels', 'kernelSize'],
  lstm:               ['hiddenSize'],
  gru:                ['hiddenSize'],
  rnn:                ['hiddenSize'],
  bidirectionalLSTM:  ['hiddenSize'],
  groupNorm:          ['numGroups'],
  embedding:          ['numEmbeddings', 'embeddingDim'],
  multiHeadAttention: ['numHeads'],
  groupedQueryAttention: ['numHeads', 'numKVHeads'],
  causalAttention:    ['numHeads'],
  transformerBlock:   ['numHeads'],
  positionalEncoding: ['maxLen'],
  maxpool2d:          ['kernelSize'],
  avgpool2d:          ['kernelSize'],
  adaptiveAvgPool2d:  ['outputSize'],
  upsample:           ['scaleFactor'],
  attention:          ['numHeads'],
  selfAttention:      ['numHeads'],
  patchEmbed:         ['patchSize', 'embedDim'],
  seBlock:            ['reductionRatio'],
};

/**
 * `dropout.p` and `dropPath.dropRate` are deliberately absent from the table
 * above: zero is a legitimate value for both, meaning "no dropout", so
 * requiring them would report a working layer as broken.
 */
export function isMissingParamValue(val: unknown): boolean {
  if (val === undefined || val === null || val === '') return true;
  if (typeof val === 'number' && val === 0) return true;
  if (Array.isArray(val) && (val.length === 0 || val.every(v => v === 0))) return true;
  return false;
}

export interface MissingParamHit {
  componentId: string;
  componentName: string;
  componentType: string;
  params: string[];
}

/** Every layer on the graph that is missing a parameter it cannot run without. */
export function findMissingParams(
  components: Array<{ id: string; name?: string; type: string; params?: Record<string, unknown> }>,
): MissingParamHit[] {
  const out: MissingParamHit[] = [];
  for (const c of components) {
    const required = REQUIRED_PARAMS[c.type];
    if (!required) continue;
    const missing = required.filter(k =>
      isMissingParamValue(c.params?.[k])
      && (PARAM_ALIASES[k] ?? []).every(alt => isMissingParamValue(c.params?.[alt])));
    if (missing.length) {
      out.push({
        componentId: c.id,
        componentName: c.name ?? c.type,
        componentType: c.type,
        params: missing,
      });
    }
  }
  return out;
}
