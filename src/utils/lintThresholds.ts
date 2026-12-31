/**
 * lintThresholds.ts — the single source of truth for every numeric threshold
 * used by the architecture linter.
 *
 * Why this file exists: the same rules run in two places — the in-app advisor
 * (architectureAdvisor.ts, on a ModelArchitecture graph) and the CI action
 * (.github/actions/neurarch-lint, on PyTorch source). They used to carry their
 * own copies of "8 layers", "p > 0.65", etc., and silently drifted apart. Both
 * now import these constants (the CI action via the esbuild bundle of
 * lintEngine.ts), and lintEngine.test.ts asserts the bundle exposes the same
 * values — so a threshold can only ever be changed in one place.
 */

/** Dropout p above this starves the network of signal (R13 / high-dropout). */
export const HIGH_DROPOUT_P = 0.65;

/** ≥ this many conv/linear layers with no residual ⇒ vanishing-gradient warn (R09). */
export const DEEP_NO_RESIDUAL_MIN_LAYERS = 8;

/** ≥ this many non-I/O layers with no normalization ⇒ info (R12). */
export const DEEP_NO_NORM_MIN_LAYERS = 7;

/** Saturating activations (sigmoid/tanh) in a net deeper than this ⇒ info (R11). */
export const VANISHING_MIN_LAYERS = 5;

/** Activation tensors above this element count are flagged as memory-heavy (R14). */
export const LARGE_ACTIVATION_MAX_ELEMENTS = 50_000_000;

/**
 * SwiGLU intermediateSize / embedDim ratio is "standard" inside [min, max] (R17).
 * The max is 6, not LLaMA's 8/3 neighbourhood: the 103 dense SwiGLU checkpoints
 * in the committed /m/ snapshots (2026-10-22) run up to 5.83 (Qwen2.5-1.5B,
 * 8960 / 1536) and 22 of them are above 5, so a max of 5 flagged published
 * models, Qwen2.5-7B (5.29) among them, as non-standard. None is above 6.
 */
export const SWIGLU_RATIO_MIN = 2;
export const SWIGLU_RATIO_MAX = 6;

/**
 * A single Linear with more than this many parameters (inFeatures × outFeatures)
 * is flagged (R30 / huge-linear-params). 1e9 params ≈ 4 GB float32 — above any
 * real LM head or FFN matrix, so it almost always means a feature map was
 * flattened into a dense layer without pooling first.
 */
export const LARGE_LINEAR_MAX_PARAMS = 1_000_000_000;

/** Reference context length for the KV-cache budget check (R35). */
export const KV_BUDGET_CONTEXT_TOKENS = 8192;

/** fp16 KV cache above this at the reference context ⇒ warning (R35). 4 GB is
 *  half an RTX 4090 gone to cache for ONE sequence before weights load. */
export const KV_BUDGET_MAX_GB = 4;

/** ≥ this many attention layers ⇒ recommend depth-scaled init (R33). */
export const SCALED_INIT_MIN_ATTENTION_LAYERS = 8;

/**
 * Frozen snapshot consumed by the drift test. Keep keys in sync with the
 * exports above; lintEngine.test.ts compares this against the bundled copy so a
 * change here that doesn't reach the CI bundle fails the suite.
 */
export const LINT_THRESHOLDS = {
  HIGH_DROPOUT_P,
  DEEP_NO_RESIDUAL_MIN_LAYERS,
  DEEP_NO_NORM_MIN_LAYERS,
  VANISHING_MIN_LAYERS,
  LARGE_ACTIVATION_MAX_ELEMENTS,
  SWIGLU_RATIO_MIN,
  SWIGLU_RATIO_MAX,
  LARGE_LINEAR_MAX_PARAMS,
  KV_BUDGET_CONTEXT_TOKENS,
  KV_BUDGET_MAX_GB,
  SCALED_INIT_MIN_ATTENTION_LAYERS,
} as const;
