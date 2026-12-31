import type { MLComponent, ModelArchitecture } from '@/types';
import { estimateLayerParams } from './paramEstimator';
import type { HFModelConfig } from './hfModelLoader';

/**
 * Where this imported graph came from. The verifier uses this to pick
 * source-specific checks (HF gets a "block count vs num_hidden_layers"
 * sanity check; others get the generic structural checks only).
 */
export type ImportSource =
  | { kind: 'hf'; modelId: string; config?: HFModelConfig | null }
  | { kind: 'paper'; arxivId?: string }
  | { kind: 'code'; filename?: string }
  | { kind: 'template'; folder?: string }
  | { kind: 'onnx'; filename?: string }
  | { kind: 'safetensors'; filename?: string };

export interface VerifyResult {
  ok: boolean;
  /** Short single-line failure summary. Safe to surface in a banner. */
  reason?: string;
  /** Expanded explanation with a machine-readable [code] tag. */
  details?: string;
  metrics: {
    bodyComponents: number;
    paramEstimate: number;
    transformerBlockCount: number;
  };
}

const IO_TYPES = new Set(['input', 'output', 'stickyNote']);

const ATTN_TYPES = new Set([
  'attention',
  'selfAttention',
  'crossAttention',
  'multiHeadAttention',
  'groupedQueryAttention',
  'causalAttention',
  'transformerBlock',
  'windowAttention',
  'localAttention',
  'linearAttention',
  // Every block that mixes along the sequence, not only attention. Hybrid
  // stacks count their recurrent and latent mixers as layers too: Nemotron-H
  // declares 52 hidden layers of which 6 are attention and 23 Mamba-2, and an
  // attention-only count rejected every Nemotron-H at the front door as "ran
  // short" (production walk, 2026-11-04).
  'mla',
  'mamba',
  'mamba2',
  'gatedDeltaNet',
]);

const MIN_BODY_COMPONENTS = 2;

type GraphLike =
  | Pick<ModelArchitecture, 'components'>
  | { architecture: Pick<ModelArchitecture, 'components'> }
  | null
  | undefined;

/**
 * Cheap structural sanity gate run after every importer. Returns ok=false
 * with a human-readable reason when the imported graph is obviously degenerate
 * (no body layers, no learnable params, or — for HF — the body is far smaller
 * than the source config claims). Callers should NOT push a failed graph into
 * the store; instead surface `reason` to the user so they understand why the
 * import was rejected.
 */
export function verifyImportedArchitecture(
  arch: GraphLike,
  source: ImportSource,
): VerifyResult {
  const result = runStructuralCheck(arch, source);
  // Fire-and-forget telemetry. Dynamic import keeps the verifier free of a
  // hard dependency on Supabase / PostHog (mirrors agentClient's pattern).
  import('@/utils/telemetry')
    .then(({ track }) => track('arch_verifier_ran', {
      source_kind:              source.kind,
      ok:                       result.ok,
      reason_code:              result.ok ? null : extractReasonCode(result.details),
      body_components:          result.metrics.bodyComponents,
      param_estimate:           result.metrics.paramEstimate,
      transformer_block_count:  result.metrics.transformerBlockCount,
    }))
    .catch(() => { /* telemetry must never break the verifier */ });
  return result;
}

function extractReasonCode(details?: string): string | null {
  // details has the shape "[architectureVerifier:<code>] ..." — pull the code
  // so analytics can group by failure mode without scanning free text.
  if (!details) return null;
  const m = details.match(/^\[architectureVerifier:([a-z-]+)\]/);
  return m ? m[1] : null;
}

function runStructuralCheck(
  arch: GraphLike,
  source: ImportSource,
): VerifyResult {
  const empty = { bodyComponents: 0, paramEstimate: 0, transformerBlockCount: 0 };

  if (!arch) {
    return fail(source, 'empty', 'Importer returned null.', empty);
  }
  const components: MLComponent[] =
    'architecture' in arch
      ? (arch.architecture?.components ?? [])
      : (arch.components ?? []);

  const body = components.filter(c => !IO_TYPES.has(c.type));
  const paramEstimate = components.reduce(
    (s, c) => s + estimateLayerParams(c.type, c.params ?? {}, c.inputShape as number[] | undefined),
    0,
  );
  const transformerBlockCount = body.filter(c => ATTN_TYPES.has(c.type)).length;
  const metrics = { bodyComponents: body.length, paramEstimate, transformerBlockCount };

  if (body.length < MIN_BODY_COMPONENTS) {
    return fail(
      source,
      'degenerate-graph',
      `Imported graph has only ${body.length} non-IO component${body.length === 1 ? '' : 's'}. ` +
        `The importer most likely fell through without recognising the architecture.`,
      metrics,
    );
  }

  if (paramEstimate === 0) {
    return fail(
      source,
      'zero-params',
      `Imported graph has ${body.length} layers but zero estimated parameters ` +
        `(no weight-carrying ops detected).`,
      metrics,
    );
  }

  // HF-specific: graph should contain at least roughly as many attention blocks
  // as the source config claims hidden layers. We tolerate undercount up to ~50%
  // because encoder-decoder graphs split the attention across two stacks and the
  // fallback reconstruction can omit some blocks legitimately. Overcount is fine.
  if (source.kind === 'hf' && source.config) {
    const cfg = source.config;
    const claimedLayers =
      (cfg.num_hidden_layers as number | undefined) ??
      (cfg as { n_layer?: number }).n_layer ??
      (cfg as { num_layers?: number }).num_layers ??
      0;
    if (claimedLayers > 0 && transformerBlockCount > 0) {
      const minExpected = Math.max(1, Math.floor(claimedLayers / 2));
      if (transformerBlockCount < minExpected) {
        return fail(
          source,
          'block-count-mismatch',
          `Config claims ${claimedLayers} hidden layers but graph contains only ` +
            `${transformerBlockCount} attention block${transformerBlockCount === 1 ? '' : 's'}. ` +
            `The fallback reconstruction likely ran short.`,
          metrics,
        );
      }
    }
  }

  return { ok: true, metrics };
}

function fail(
  source: ImportSource,
  code: string,
  reason: string,
  metrics: VerifyResult['metrics'],
): VerifyResult {
  const tag = sourceTag(source);
  return {
    ok: false,
    reason: `${tag}: ${reason}`,
    details: `[architectureVerifier:${code}] ${reason}`,
    metrics,
  };
}

function sourceTag(source: ImportSource): string {
  switch (source.kind) {
    case 'hf':           return `HF model "${source.modelId}"`;
    case 'paper':        return source.arxivId ? `Paper ${source.arxivId}` : 'Paper import';
    case 'code':         return source.filename ? `Code "${source.filename}"` : 'Code import';
    case 'template':     return source.folder ? `Template "${source.folder}"` : 'Template import';
    case 'onnx':         return source.filename ? `ONNX "${source.filename}"` : 'ONNX import';
    case 'safetensors':  return source.filename ? `Safetensors "${source.filename}"` : 'Safetensors import';
  }
}
