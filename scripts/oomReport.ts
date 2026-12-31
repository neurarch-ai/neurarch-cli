/**
 * The engine behind `npx neurarch oom`: read a CUDA out-of-memory message,
 * size the job from its model with the same plan everything else uses, and
 * hand both to `diagnoseOom`. Separate from `src/utils/oomDiagnosis.ts` only
 * because loading a model touches the disk or the Hub; the diagnosis is pure.
 */
import type { AttentionImpl } from '../src/utils/modelPlan';
import type { InferencePrecision } from '../src/utils/inferenceMemory';
import { diagnoseOom, type JobFacts, type OomDiagnosis } from '../src/utils/oomDiagnosis';
import { oomFactsForModel } from '../src/utils/oomFacts';
import { defaultLoader, type LoadModel } from './rightsize';

export interface OomOptions {
  model?: string;
  batch?: number;
  seqLen?: number | null;
  step?: number | null;
  attention?: AttentionImpl;
  /** Size the job as generation: weights + KV cache, not a training peak. `seqLen` is then the prompt. */
  inference?: { genTokens?: number; precision?: InferencePrecision };
  loadModel?: LoadModel;
}

export async function oomReport(text: string, opts: OomOptions = {}): Promise<{ diagnosis: OomDiagnosis; facts: JobFacts; error?: string }> {
  let facts: JobFacts = { step: opts.step ?? null, batch: opts.batch ?? null, ...(opts.inference ? { mode: 'inference' as const } : {}) };
  if (opts.model) {
    const loaded = await (opts.loadModel ?? defaultLoader)(opts.model);
    if ('error' in loaded) return { diagnosis: diagnoseOom(text, facts), facts, error: loaded.error };
    facts = oomFactsForModel(loaded.model, opts);
  }
  return { diagnosis: diagnoseOom(text, facts), facts };
}

export { renderOomText } from '../src/utils/oomDiagnosis';
