/**
 * One job's requested-versus-needed judgement, as `npx neurarch rightsize`
 * writes it: the sizing, the verdict, the conservative-bound check and the
 * dollar figure it is willing to claim.
 *
 * Lifted out of `scripts/rightsize.ts` on 2026-10-19 because the homepage card
 * said it ran "the function the CLI runs" and did not: it called `classify` on
 * its own sizing, read `batch` on a multi-card row as the global batch where
 * the CLI reads it per card, and skipped the conservative bound, so on its own
 * example week it claimed $294 the CLI claims nothing for. Both now call
 * `judgeJob`, so the card cannot print a row the report would not.
 *
 * Pure: no network, no disk. The caller loads the graph.
 */
import { buildPlan, upperPeakGb, UPPER_COVERAGE, withSeqLen, trainingPeakFor, peakInputsOf, type AttentionImpl, type ModelPlan } from './modelPlan';
import { propagateShapes } from './shapeInference';
import { HEADROOM, classify, labelOf, type Card, type Config, type Verdict } from './rightsizeCore';
import type { ModelArchitecture } from '../types';

/**
 * A graph whose shapes cannot be believed, named, or null. Today one case: a
 * token embedding fed an image tensor (a vision config read as if its patches
 * were token ids), which multiplies every activation by the pixel count and
 * would put a confident "under" on a job that ran fine. A verdict on a graph
 * like that is not a weak verdict, it is a wrong one.
 */
export function untrustworthy(model: ModelArchitecture): string | null {
  const shapes = propagateShapes(model).shapes;
  for (const c of model.components) {
    if (c.type !== 'embedding') continue;
    const inShape = shapes.get(c.id)?.in;
    if (Array.isArray(inShape) && inShape.length >= 3) {
      return `the graph read from this config feeds a ${inShape.length}-D tensor into a token embedding (${c.name}), so its activation sizes cannot be trusted`;
    }
  }
  return null;
}

/**
 * Training peak for one job.
 *
 * Full fine-tuning is `buildPlan`'s own peak at the job's global batch, sized
 * for the job's attention kernel through the same `attention` option every
 * other plan takes (scores stored only under eager). With a LoRA
 * rank, the base is frozen in bf16 (2 bytes per parameter) and only the
 * adapters carry gradients and AdamW state (16 bytes per parameter, times the
 * same OPTIMIZER_K the full peak uses); activations are kept, because the
 * backward pass to the adapters still runs through every frozen layer.
 * Adapters sit on every Linear except the output head (PEFT's all-linear).
 * The LoRA arithmetic is `modelPlan.ts::trainingPeakFor`, the same function
 * the `--lora` change record calls, so the two cannot print two numbers.
 */
export function peakFor(
  model: ModelArchitecture,
  batch: number,
  loraRank: number | null,
  attention: AttentionImpl = 'sdpa',
): { plan: ModelPlan; peakGb: number; error?: string } {
  const plan = buildPlan(model, { run: { batchSize: batch }, attention });
  if (plan.model.params <= 0) return { plan, peakGb: 0, error: plan.run.blockers[0]?.title ?? 'no parameters to size' };
  if (loraRank == null) return { plan, peakGb: plan.cost.peakGb };
  const peak = plan.lora?.presets.allLinear.modules ? trainingPeakFor(peakInputsOf(plan), { peft: 'lora', rank: loraRank }) : null;
  if (!peak) return { plan, peakGb: 0, error: 'lora_rank given, but the graph has no Linear layer an adapter can sit on' };
  return { plan, peakGb: peak.peakGb };
}

/** What a job asked for. `batch` is per card, as a scheduler writes it. */
export interface JobRequest {
  card: string;
  count: number;
  batch: number;
  hours: number;
  seqLen: number | null;
  loraRank: number | null;
  attention: AttentionImpl;
}

export type JobJudgement =
  | { verdict: 'unknown'; seqLen: number | null; reason: string }
  | {
    verdict: Exclude<Verdict, 'unknown'>;
    seqLen: number | null;
    reason: string | null;
    peakGb: number;
    needGb: number;
    upperNeedGb: number;
    smallestCard: string | null;
    fit: 'fits' | 'borderline' | null;
    rightSized: (Config & { label: string }) | null;
    savedUsd: number;
    plan: ModelPlan;
  };

/**
 * The judgement for one job on a loaded graph. A multi-card job is sized as
 * one model sharded across its cards: the peak at the GLOBAL batch (per-card
 * batch x cards) against the summed capacity (see the report's METHOD).
 */
export function judgeJob(loaded: ModelArchitecture, j: JobRequest, req: Config, cards: Card[]): JobJudgement {
  const { model, seqLen } = withSeqLen(loaded, j.seqLen);
  const distrust = untrustworthy(model);
  if (distrust) return { verdict: 'unknown', seqLen, reason: distrust };
  const sized = peakFor(model, j.batch * j.count, j.loraRank, j.attention);
  if (sized.error) return { verdict: 'unknown', seqLen, reason: sized.error };
  const needGb = sized.peakGb * HEADROOM;
  const upperNeedGb = upperPeakGb(sized.peakGb) * HEADROOM;
  const c = classify(needGb, req, cards);
  // The capacity the verdict rests on, and whether the upper bound fits it.
  const restsOn = c.verdict === 'over' ? c.rightSized : c.verdict === 'right-sized' ? req : null;
  const fit = restsOn == null ? null : upperNeedGb <= restsOn.gb ? 'fits' : 'borderline';
  // A borderline right-size claims only what the UPPER bound supports: the
  // request it would right-size to, which may be the request itself.
  const claim = fit === 'borderline' && c.verdict === 'over' ? classify(upperNeedGb, req, cards) : c;
  const savedUsd = claim.verdict === 'over' && claim.rightSized ? Math.max(0, (req.hourly - claim.rightSized.hourly) * j.hours) : 0;
  const measure = `borderline: the upper bound (${upperNeedGb.toFixed(1)} GB with headroom, ${Math.round(UPPER_COVERAGE * 100)}% of held-out runs) does not fit ${restsOn?.gb ?? 0} GB; measure once`;
  const reason = c.verdict === 'under'
    ? `predicted peak ${sized.peakGb.toFixed(1)} GB x ${HEADROOM} does not fit ${req.gb} GB: the job OOMed or relied on something the graph does not declare`
    : c.verdict === 'right-sized' ? (fit === 'borderline' ? measure : null)
    : `${c.rightSized!.gb} GB holds the ${needGb.toFixed(1)} GB the job needed`
      + (c.rightSized!.count < req.count ? `; ${req.count} cards to ${c.rightSized!.count}: the same work on fewer cards takes longer, so read the figure as capacity reserved and not needed` : '')
      + (fit === 'borderline'
        ? `; ${measure}, so the not-needed figure is claimed only down to ${claim.verdict === 'over' && claim.rightSized ? labelOf(claim.rightSized) : 'the request itself'}, which holds the upper bound`
        : '');
  return {
    verdict: c.verdict as Exclude<Verdict, 'unknown'>,
    seqLen,
    reason,
    peakGb: sized.peakGb,
    needGb,
    upperNeedGb,
    smallestCard: c.smallestCard,
    fit,
    rightSized: c.rightSized ? { ...c.rightSized, label: labelOf(c.rightSized) } : null,
    savedUsd,
    plan: sized.plan,
  };
}
