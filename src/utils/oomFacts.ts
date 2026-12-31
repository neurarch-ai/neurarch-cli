/**
 * oomFacts: what the plan knows about a job, in the shape `diagnoseOom` reads.
 *
 * Moved out of scripts/oomReport.ts so the CLI (`npx neurarch oom`) and the
 * neurarch-mcp `diagnose_oom` tool size a job with one function. Both reach it
 * through lib/modelPlan.bundle.mjs (src/utils/planBundle.entry.ts), so the
 * facts an agent sees next to its OOM are the facts the CLI prints.
 *
 * Pure: no network, no torch. Loading the model is the caller's job.
 */
import type { ModelArchitecture } from '@/types';
import { buildPlan, withSeqLen, DEFAULT_SEQ_LEN, type AttentionImpl } from './modelPlan';
import { inferencePeakFor, DEFAULT_INFERENCE_BATCH, type InferencePrecision } from './inferenceMemory';
import type { JobFacts } from './oomDiagnosis';

/** The training batch the CLI assumes when none is given. */
export const DEFAULT_OOM_TRAIN_BATCH = 32;

export function vocabOf(model: ModelArchitecture): number | null {
  for (const c of model.components) {
    const v = Number((c.params as Record<string, unknown> | undefined)?.vocabSize);
    if (Number.isFinite(v) && v > 0) return v;
  }
  return null;
}

/** The job facts the plan can give for one model at one batch. */
export function factsFor(model: ModelArchitecture, batch: number, seqLen: number | null, attention: AttentionImpl, step: number | null): JobFacts {
  const sized = withSeqLen(model, seqLen);
  const plan = buildPlan(sized.model, { run: { batchSize: batch }, attention });
  const act = plan.cost.activationGb;
  return {
    predictedPeakGb: plan.cost.peakGb,
    predictedUpperGb: plan.cost.peakGbUpper,
    upperK: plan.cost.upperBound.multiplier,
    upperCoverage: plan.cost.upperBound.coverage,
    footprintGb: act != null ? plan.cost.peakGb - act : null,
    activationPerSampleGb: act != null && batch > 0 ? act / batch : null,
    batch,
    step,
    vocabSize: vocabOf(model),
    seqLen: sized.seqLen,
  };
}

/**
 * The job facts for an inference job: the inference peak (weights at the
 * precision plus the KV cache at the last token), with the KV cache of one
 * sequence standing where a training job's per-sample activations stand, so
 * the batch-that-fits arithmetic in the diagnosis is the same closed form.
 */
export function inferenceFactsFor(
  model: ModelArchitecture,
  batch: number,
  promptTokens: number | null,
  inference: { genTokens?: number; precision?: InferencePrecision },
  step: number | null,
): JobFacts {
  const prompt = promptTokens ?? withSeqLen(model, null).seqLen ?? DEFAULT_SEQ_LEN;
  const ip = inferencePeakFor(model, { batch, promptTokens: prompt, genTokens: inference.genTokens, precision: inference.precision });
  if (!ip) return { mode: 'inference', batch, step };
  return {
    mode: 'inference',
    predictedPeakGb: ip.peakGb,
    footprintGb: ip.weightsGb,
    activationPerSampleGb: ip.kvPerSequenceGb,
    batch,
    step,
    vocabSize: vocabOf(model),
    seqLen: ip.promptTokens,
  };
}

export interface OomJobOptions {
  batch?: number | null;
  seqLen?: number | null;
  step?: number | null;
  attention?: AttentionImpl;
  /** Size the job as generation: weights + KV cache, not a training peak. `seqLen` is then the prompt. */
  inference?: { genTokens?: number; precision?: InferencePrecision } | null;
}

/** The facts for one model under the options the CLI and the MCP tool both take. */
export function oomFactsForModel(model: ModelArchitecture, opts: OomJobOptions = {}): JobFacts {
  return opts.inference
    ? inferenceFactsFor(model, opts.batch ?? DEFAULT_INFERENCE_BATCH, opts.seqLen ?? null, opts.inference, opts.step ?? null)
    : factsFor(model, opts.batch ?? DEFAULT_OOM_TRAIN_BATCH, opts.seqLen ?? null, opts.attention ?? 'sdpa', opts.step ?? null);
}
