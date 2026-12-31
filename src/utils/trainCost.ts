/**
 * Napkin-math cost estimator for real GPU training on Modal.
 *
 * Surfacing a number — even an approximate one — before the user clicks
 * "Run Training" closes the "wait, am I about to spend money?" gap that
 * the Auto/Sim toggle alone leaves open. Numbers are deliberately
 * conservative: rounding errors push UP, not down.
 */

import type { ModelArchitecture } from '@/types';
import { estimateLayerParams } from './paramEstimator';
import { estimateLayerFlops } from './flopsEstimator';
import { MODAL_SKU_TO_GPU_ID, gpuById, rooflineTime } from './hardwareSpecs';
import type { DatasetChoice, GpuSku } from './realTrainer';

/**
 * Modal published hourly rates (USD/hr, 2026-Q2 snapshot). When Modal
 * adjusts prices, change here — these are the single source of truth for
 * the Train tab cost estimate. Physics (TFLOPS / bandwidth) come from
 * hardwareSpecs via MODAL_SKU_TO_GPU_ID.
 *
 * `speedFactor` is kept for backward compatibility with older call sites;
 * the step-time model below uses the roofline instead.
 */
export interface GpuSpec {
  hourlyUsd: number;
  speedFactor: number;
  label: string;
}

// Rates are Modal's on-demand list prices (per-second price x 3600), the
// rates effective 2026-12-01 (Modal's November notice; the rates before were
// verified against modal.com/pricing on 2026-08-19 and matched it to the cent). The big-SKU rows had drifted badly
// (H100 was quoted at $8.30 vs the real $3.95) — when these move again, fix
// them here and every estimate in the app follows.
export const GPU_CATALOG: Record<GpuSku, GpuSpec> = {
  'T4':         { hourlyUsd: 0.54, speedFactor: 0.55, label: 'T4 (16 GB)' },
  'L4':         { hourlyUsd: 0.74, speedFactor: 0.80, label: 'L4 (24 GB)' },
  'A10G':       { hourlyUsd: 0.99, speedFactor: 1.00, label: 'A10G (24 GB)' },
  'L40S':       { hourlyUsd: 1.99, speedFactor: 2.50, label: 'L40S (48 GB)' },
  'A100-40GB':  { hourlyUsd: 2.19, speedFactor: 2.20, label: 'A100 (40 GB)' },
  'A100-80GB':  { hourlyUsd: 2.69, speedFactor: 2.40, label: 'A100 (80 GB)' },
  'H100':       { hourlyUsd: 4.29, speedFactor: 4.50, label: 'H100 (80 GB)' },
  'H200':       { hourlyUsd: 4.99, speedFactor: 5.50, label: 'H200 (141 GB)' },
};

/** Usable VRAM per SKU (GB). Mirrors the labels above; used only to pick a
 *  sensible default card, never to hard-block a user's explicit choice. */
const GPU_VRAM_GB: Record<GpuSku, number> = {
  'T4': 16, 'L4': 24, 'A10G': 24, 'L40S': 48,
  'A100-40GB': 40, 'A100-80GB': 80, 'H100': 80, 'H200': 141,
};

/**
 * The cheapest SKU this model actually fits on, with the reasoning spelled
 * out — the "default with a receipt" pattern: the launch card used to
 * hard-code A10G, which for the typical sub-10M-param model quietly doubled
 * the bill over a T4 for zero benefit.
 *
 * Fit rule: training footprint (weights + grads + Adam moments ≈ params×16
 * bytes) needs ~3× headroom for activations and the framework. Deliberately
 * conservative — a default that OOMs teaches the user to distrust every other
 * default in the product.
 */
export function pickDefaultGpu(model: ModelArchitecture): { sku: GpuSku; reason: string } {
  const params = totalParams(model);
  const footprintGb = (params * 16) / 1e9;
  const order = (Object.keys(GPU_CATALOG) as GpuSku[])
    .sort((a, b) => GPU_CATALOG[a].hourlyUsd - GPU_CATALOG[b].hourlyUsd);
  for (const sku of order) {
    const vram = GPU_VRAM_GB[sku];
    if (footprintGb * 3 <= vram) {
      const headroom = footprintGb > 0 ? (vram / footprintGb) : Infinity;
      const headroomStr = Number.isFinite(headroom) ? `${Math.floor(headroom)}x headroom` : 'trivial footprint';
      return {
        sku,
        reason: `${GPU_CATALOG[sku].label} at $${GPU_CATALOG[sku].hourlyUsd.toFixed(2)}/h is the cheapest card that fits: ~${footprintGb < 0.1 ? '<0.1' : footprintGb.toFixed(1)} GB training footprint vs ${vram} GB VRAM (${headroomStr}). A bigger card would only cost more.`,
      };
    }
  }
  return {
    sku: 'H200',
    reason: `Training footprint ~${footprintGb.toFixed(0)} GB needs the largest card offered (H200, 141 GB), and may still not fit on one GPU.`,
  };
}

/** Fixed startup overhead: container cold start + dataset download. */
const STARTUP_OVERHEAD_SEC = 15;

/** Approximate sample counts for built-in datasets. */
/**
 * Rows per built-in dataset choice.
 *
 * Every number here is a teaching set, and for a long time this table WAS the
 * workload model: `estimateTrainCost` had no other way to learn how much data
 * a run would see, so the most expensive thing the product could price was
 * 60,000 MNIST digits. That is why `/loop.json` could only ever report cents
 * of prevented spend. The table stays, because these are the datasets the
 * in-app trainer actually offers; what changed is that a caller who knows the
 * real workload can now say so (`opts.samples`), and one who does not gets
 * told which of the two it got.
 */
const DATASET_SAMPLES: Record<DatasetChoice, number> = {
  tabular: 10_000,
  mnist:   60_000,
  cifar10: 50_000,
  custom:  10_000, // unknown — assume tabular-ish
  huggingface: 50_000, // typical mid-size HF dataset; cost is approximate
  image_zip: 5_000,    // capped at 5k samples in Modal trainer to avoid OOM
};

export interface TrainCostEstimate {
  /** Total params in the model. */
  params: number;
  /** False when the run cannot realistically finish on one GPU (over a day
   *  of estimated wall clock; the backend hard-kills long before that). The
   *  UI must say so instead of deadpanning a six-digit dollar figure. */
  practical: boolean;
  /** Estimated seconds per epoch on an A10G. */
  secPerEpoch: number;
  /** Estimated total wall time in seconds (incl. startup overhead). */
  totalSec: number;
  /** Estimated cost in USD (only meaningful for GPU mode). */
  costUsd: number;
  /** Human-formatted time string. */
  timeLabel: string;
  /** Human-formatted cost string. */
  costLabel: string;
  /** Rows this price is for. Every other number here scales with it. */
  samples: number;
  /**
   * Where `samples` came from. 'stated' is a number the caller read off the
   * task; 'dataset-default' is this module's row for the built-in dataset, and
   * a surface printing a price built on one owes the reader the word
   * "assumed", the same way `preflightReport` already does.
   */
  samplesBasis: 'stated' | 'dataset-default';
  /** Forward MACs per sample this price was computed from. */
  forwardMacs: number;
  /**
   * How those MACs were obtained.
   *
   * 'unshaped' is the one to watch. A graph with no propagated shapes does not
   * fail loudly here, it prices low: `estimateLayerFlops` reads a convolution's
   * output height and width off `outputShape` and defaults BOTH to 1 when it is
   * missing, so a conv over a 1024x1024 image is costed as a conv over a single
   * pixel, a million-fold under-read that arrives as a small, plausible dollar
   * figure. Every candidate the generator produced was priced this way. A
   * surface showing an 'unshaped' price is showing a floor, not an estimate.
   */
  macsBasis: 'given' | 'shapes' | 'unshaped';
}

function totalParams(model: ModelArchitecture): number {
  return model.components.reduce(
    (sum, c) => sum + estimateLayerParams(c.type, c.params, (c.inputShape as number[]) ?? []),
    0,
  );
}

/**
 * Forward MACs per sample, from the shapes the graph is carrying.
 *
 * Returns 0 when the graph has no propagated shapes, which the caller must
 * distinguish from "this model does no arithmetic": it used to fall back to the
 * parameter count in here, where the fallback was invisible to everyone above.
 */
function totalForwardMacsFromShapes(model: ModelArchitecture): number {
  return model.components.reduce(
    (sum, c) => sum + estimateLayerFlops(
      c.type, c.params, (c.inputShape as number[]) ?? [], (c.outputShape as number[]) ?? [],
    ),
    0,
  );
}

function fmtTime(sec: number): string {
  if (sec < 60)        return `${Math.ceil(sec)}s`;
  if (sec < 3600)      return `${Math.ceil(sec / 60)}m`;
  if (sec < 86_400)    return `${(sec / 3600).toFixed(1)}h`;
  if (sec < 31_536_000) return `~${(sec / 86_400).toFixed(1)} days`;
  // A '1068450.5h' label shipped once. Nobody can read that; nobody should.
  return `~${Math.round(sec / 31_536_000)} years`;
}

/**
 * A price, at every size a real run comes in.
 *
 * This used to return the string 'n/a' for anything at or above $10,000, which
 * is the exact range where a verifier that refuses runs is worth anything. The
 * intent was right (a six-digit deadpan figure had shipped once, and nobody
 * can read `$1068450.5`), but the fix silenced the number instead of writing
 * it: an estimate of $47,000 was displayed as if we had no estimate at all.
 * Large numbers are grouped and rounded to something a person can say out
 * loud, and `practical` remains the separate flag for "this will not finish on
 * one GPU in a day".
 */
function fmtCost(usd: number): string {
  if (usd < 0.01)    return '<$0.01';
  if (usd < 1)       return `~$${usd.toFixed(2)}`;
  if (usd < 1_000)   return `~$${usd.toFixed(1)}`;
  if (usd < 1e6)     return `~$${Math.round(usd).toLocaleString('en-US')}`;
  if (usd < 1e9)     return `~$${(usd / 1e6).toFixed(usd < 1e7 ? 1 : 0)}M`;
  return `~$${(usd / 1e9).toFixed(1)}B`;
}

/** Per-step floor that the roofline does not model: Python, the data loader,
 *  kernel launches, and the optimizer/bookkeeping around each step.
 *
 *  It is NOT one constant, because it was measured in two regimes that are two
 *  orders of magnitude apart:
 *
 *    LM fine-tune, A10G, 2026-08-19 (median of real per-step timings):
 *      SmolLM2-135M  batch 1  0.598 s/step
 *      SmolLM2-135M  batch 4  0.654 s/step   (4x the work, +9% time)
 *      SmolLM2-360M  batch 1  0.660 s/step   (2.7x the params, +10% time)
 *
 *    Small vision, T4, 2026-08-18 (the recorded MNIST run behind the landing
 *    page's "$0.04" claim): simple-cnn, 15 epochs, batch 32, ~3 min wall.
 *      60k samples / 32 = 1,875 steps/epoch, ~11 s/epoch  =>  ~6 ms/step.
 *
 *  A single 0.5 s floor priced that MNIST run at 3.9 h and $2.30, roughly 80x
 *  its real cost, because the floor was calibrated only on the fine-tune side
 *  where TRL, the tokenizer and fat optimizer state dominate. Interpolating
 *  between the two anchors on a log scale keeps the fine-tune numbers exactly
 *  where the calibration put them and stops the small end lying.
 *
 *  Both ends stay pessimistic on purpose: 10 ms against a measured 6 ms, and
 *  0.5 s against a measured median of ~0.6 s. This drives a real bill, so an
 *  under-estimate is the expensive direction to be wrong in.
 */
const STEP_OVERHEAD_SMALL_SEC = 0.012;
const STEP_OVERHEAD_LARGE_SEC = 0.5;
/** Params at each anchor: below the first, a plain training loop; above the
 *  second, the fine-tune regime the 0.5 s was measured in. */
/** Two live T4 calibration runs (2026-08-21, scripts/calibrate-train-cost.ts
 *  --live) falsified the old assumption that this floor starts climbing at 1M:
 *  a 5.8M-param MLP predicted/measured at 1.09, but a 28M-param MLP measured
 *  ~13 ms/step against an interpolated 144 ms (4.3x pessimistic). The 0.5 s
 *  anchor was measured on the LM FINE-TUNE pipeline (tokenizer, LoRA, fat
 *  optimizer state): that cost belongs to the pipeline, not the parameter
 *  count, and a plain codegen training loop stays on the floor well past 28M.
 *  So the floor is flat to 30M (both live points inside) and climbs toward the
 *  fine-tune figure only across 30M→135M, where models that size in this
 *  product are in practice LM fine-tunes. That stretch is still interpolation;
 *  nothing between 30M and 135M has been measured. */
const STEP_OVERHEAD_SMALL_PARAMS = 3e7;
const STEP_OVERHEAD_LARGE_PARAMS = 1.35e8;

/** Datasets whose loader ships images every step (vs a resident tensor). */
const IMAGE_DATASETS = new Set<string>(['mnist', 'cifar10', 'image_zip']);
/** Measured per-sample image-pipeline cost on T4 (see the note at its use). */
const PER_SAMPLE_IMAGE_SEC = 0.0001;

export function stepOverheadSec(params: number): number {
  if (!(params > STEP_OVERHEAD_SMALL_PARAMS)) return STEP_OVERHEAD_SMALL_SEC;
  if (params >= STEP_OVERHEAD_LARGE_PARAMS) return STEP_OVERHEAD_LARGE_SEC;
  const t = Math.log(params / STEP_OVERHEAD_SMALL_PARAMS)
    / Math.log(STEP_OVERHEAD_LARGE_PARAMS / STEP_OVERHEAD_SMALL_PARAMS);
  return STEP_OVERHEAD_SMALL_SEC * Math.pow(STEP_OVERHEAD_LARGE_SEC / STEP_OVERHEAD_SMALL_SEC, t);
}

/** Conservative MFU for mixed-precision training on Modal (small models
 *  rarely reach the 40-50% a tuned large-model run gets). */
// Fraction of peak FLOPS a training step actually achieves.
//
// MEASURED against real managed runs on A10G, 2026-08-19:
//
//   model            regime      batch/seq   predicted   observed   ratio
//   Qwen2.5-7B       QLoRA       1 / 512     0.36 s      1.65 s     4.6x
//   SmolLM2-135M     full FT     1 / 256     0.013 s     ~0.57 s    ~43x
//
// Those gaps are absorbed by the per-step floor above, not by this number: the
// missing seconds barely moved with batch, which is the signature of fixed
// per-step cost rather than of unachieved FLOPS. MFU is therefore left where a
// conservative reading of the roofline puts it. The remaining known weakness
// is between the two floor anchors (roughly 1M to 135M params), where nothing
// has been measured and the interpolation is an assumption. Anything
// user-facing that reads from this should still be phrased so a wrong estimate
// cannot mislead someone into a purchase, because this drives a real bill.
const TRAIN_MFU = 0.35;

/**
 * Estimate GPU-mode training cost for the given config.
 *
 * Per-step time is a roofline (scaling-book style), not a params heuristic:
 *   step = overhead + max(FLOPs ÷ (peak·MFU), memory traffic ÷ bandwidth)
 * FLOPs per step ≈ 3 × forward (backward is ~2× forward); memory traffic is
 * ~32 bytes/param (fp16 weights read twice + fp32 grads and Adam moments
 * read+written). Small models sit on the overhead floor; wide-shallow models
 * land on the bandwidth side — the regimes a pure-TFLOPS estimate misses.
 */
export function estimateTrainCost(
  model: ModelArchitecture,
  config: { epochs: number; batchSize: number },
  dataset: DatasetChoice,
  gpu: GpuSku = 'A10G',
  opts: { samples?: number; forwardMacs?: number } = {},
): TrainCostEstimate {
  const params = totalParams(model);
  // A stated workload wins over the dataset table. `samples` is the only input
  // here that spans nine orders of magnitude between a tutorial and a real
  // ranking model, so a caller that knows it must be able to say it.
  const stated = opts.samples != null && Number.isFinite(opts.samples) && opts.samples > 0;
  const samples = stated ? Math.round(opts.samples!) : (DATASET_SAMPLES[dataset] ?? 10_000);
  const batch = Math.max(1, config.batchSize);
  const steps = Math.max(1, Math.ceil(samples / batch));

  const spec = GPU_CATALOG[gpu] ?? GPU_CATALOG['A10G'];
  const hw = gpuById(MODAL_SKU_TO_GPU_ID[gpu] ?? 'a10g') ?? gpuById('a10g')!;
  // Forward MACs per sample, in order of trustworthiness: what the caller
  // computed off propagated shapes, what this module can read off the graph's
  // own shapes, and finally the parameter count.
  //
  // That last fallback silently priced every candidate the generator produced.
  // Seeded graphs carry no propagated shapes, so `totalForwardMacs` returned 0
  // and fell through to `params` for all of them: three CNNs whose real
  // arithmetic differed by 30x (2.7 GMAC, 7.9 GMAC, 80 GMAC over 1024x1024
  // photos) all quoted the same 12 minutes and the same $0.22. The generator
  // had the right number the whole time, in `score.totals.flops`, and now
  // passes it.
  const readMacs = totalForwardMacsFromShapes(model);
  // "Did anything propagate shapes onto this graph?" is the question, and it
  // is NOT the same as "did the MAC count come out above zero": an unshaped
  // conv layer returns a small positive number rather than nothing, which is
  // what made this invisible for so long.
  const shaped = model.components.some(
    c => Array.isArray(c.outputShape) && (c.outputShape as number[]).length > 0,
  );
  const given = opts.forwardMacs != null && Number.isFinite(opts.forwardMacs) && opts.forwardMacs > 0;
  const trustable = shaped && readMacs > 0;
  const macsBasis: TrainCostEstimate['macsBasis'] = given ? 'given' : trustable ? 'shapes' : 'unshaped';
  // Unshaped: take the larger of the two floors rather than either one. The
  // parameter count is the arithmetic of a linear layer and the under-read
  // conv total is at least the kernel, and neither is the truth.
  const forwardMacs = given ? opts.forwardMacs! : trustable ? readMacs : Math.max(readMacs, params);
  const flopsPerStep = 2 * forwardMacs * 3 * batch; // MACs→FLOPs, fwd+bwd
  const trafficBytes = params * 32;
  const roofline = rooflineTime(flopsPerStep, trafficBytes, hw, {
    computeUtilization: TRAIN_MFU,
    memoryUtilization: 0.8,
  });
  // Image datasets pay a per-SAMPLE data-pipeline cost (decode + host→device
  // copy) that the roofline cannot see, so it scales with batch size, not with
  // the model. Grounded three ways, all on T4: the recorded MNIST demo run at
  // batch 32 (~6 ms/step total → ≲0.19 ms/sample), the grounded campaign's
  // MNIST rows at batch 128 (~12-20 ms/step → ~0.12 ms/sample), and its CIFAR
  // rows (~14-68 ms/step → ~0.2 ms/sample). 0.1 ms/sample is the conservative
  // common read; without it the estimator under-read every CIFAR run in the
  // campaign by 1.5-3.6x, and under-reading is the expensive direction here.
  const dataSec = IMAGE_DATASETS.has(dataset) ? PER_SAMPLE_IMAGE_SEC * batch : 0;
  const perStepSec = stepOverheadSec(params) + dataSec + roofline.seconds;
  const secPerEpoch = steps * perStepSec;
  const totalSec = STARTUP_OVERHEAD_SEC + Math.max(1, config.epochs) * secPerEpoch;
  const costUsd = (totalSec / 3600) * spec.hourlyUsd;

  return {
    params,
    practical: totalSec <= 86_400,
    secPerEpoch,
    totalSec,
    costUsd,
    timeLabel: fmtTime(totalSec),
    costLabel: fmtCost(costUsd),
    samples,
    samplesBasis: stated ? 'stated' : 'dataset-default',
    forwardMacs,
    macsBasis,
  };
}
