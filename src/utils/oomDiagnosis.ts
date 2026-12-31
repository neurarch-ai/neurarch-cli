/**
 * oomDiagnosis: why did this job run out of GPU memory, and what is the
 * smallest change that fixes it.
 *
 * The input is the text PyTorch prints on a CUDA out-of-memory error, plus
 * whatever the plan knows about the job (its predicted peak, its weights and
 * optimizer footprint, the activation cost of one sample). The output is ONE
 * cause with the numbers that point to it, and a fix list ordered by how
 * little each fix changes the run.
 *
 * Why this exists: the reader of an OOM is increasingly a coding agent, and an
 * agent that guesses ("try a smaller batch") halves the batch until the error
 * goes away. The error message already says how much was allocated, how much
 * was reserved and not used, and how big the failing request was; next to the
 * plan's own arithmetic that is enough to tell "the job is too big for this
 * card" from "the allocator is fragmented" from "something the model does not
 * declare is holding memory". Each of those has a different fix, and only the
 * first is a smaller batch.
 *
 * Pure: no torch, no network. Every threshold is a named constant so a test
 * can pin it and a reader can argue with it.
 */

export interface OomMessage {
  /** The single allocation that failed, GB. */
  triedGb: number | null;
  /** Card capacity, GB. */
  totalGb: number | null;
  /** Free on the card at the moment of failure, GB. */
  freeGb: number | null;
  /** Everything this process holds, PyTorch or not, GB (PyTorch >= 2.1 wording). */
  processInUseGb: number | null;
  /** Live tensors, GB. */
  allocatedGb: number | null;
  /** Reserved by the caching allocator but holding no tensor, GB. */
  reservedUnallocatedGb: number | null;
  /** Reserved in total by PyTorch, GB (allocated + reserved-unallocated). */
  reservedGb: number | null;
  /** Memory other processes on the same card hold, GB, summed. */
  otherProcessesGb: number;
  /** Which wording the message used. */
  format: 'torch2' | 'torch1' | 'unknown';
}

const UNIT: Record<string, number> = { b: 1e-9, kib: 1024 / 1e9, kb: 1e-6, mib: (1024 ** 2) / 1e9, mb: 1e-3, gib: (1024 ** 3) / 1e9, gb: 1, tib: (1024 ** 4) / 1e9 };
const num = (v: string, unit: string) => Number(v.replace(/,/g, '')) * (UNIT[unit.toLowerCase()] ?? NaN);
const SIZE = String.raw`([\d.,]+)\s*(B|KiB|KB|MiB|MB|GiB|GB|TiB)`;
function grab(text: string, re: RegExp): number | null {
  const m = re.exec(text);
  if (!m) return null;
  const v = num(m[1], m[2]);
  return Number.isFinite(v) ? v : null;
}

/** Read the numbers out of a PyTorch CUDA OOM message, either wording. */
export function parseOomMessage(text: string): OomMessage | null {
  if (!/out of memory/i.test(text)) return null;
  const t = text.replace(/\s+/g, ' ');
  const triedGb = grab(t, new RegExp(String.raw`Tried to allocate ${SIZE}`, 'i'));
  // PyTorch 2.x: "GPU 0 has a total capacity of 23.68 GiB of which 1.23 GiB is free."
  const total2 = grab(t, new RegExp(String.raw`total capacity of ${SIZE}`, 'i'));
  if (total2 != null) {
    const allocatedGb = grab(t, new RegExp(String.raw`${SIZE} is allocated by PyTorch`, 'i'));
    const reservedUnallocatedGb = grab(t, new RegExp(String.raw`${SIZE} is reserved by PyTorch but unallocated`, 'i'));
    let other = 0;
    for (const m of t.matchAll(new RegExp(String.raw`Process \d+ has ${SIZE} memory in use`, 'gi'))) {
      const v = num(m[1], m[2]);
      if (Number.isFinite(v)) other += v;
    }
    const processInUseGb = grab(t, new RegExp(String.raw`this process has ${SIZE} memory in use`, 'i'));
    // A "Process N has ..." line also describes this process when it is the only one listed with no "this process" clause.
    return {
      triedGb,
      totalGb: total2,
      freeGb: grab(t, new RegExp(String.raw`of which ${SIZE} is free`, 'i')),
      processInUseGb,
      allocatedGb,
      reservedUnallocatedGb,
      reservedGb: allocatedGb != null && reservedUnallocatedGb != null ? allocatedGb + reservedUnallocatedGb : null,
      otherProcessesGb: processInUseGb != null ? other : 0,
      format: 'torch2',
    };
  }
  // PyTorch 1.x: "(GPU 0; 14.76 GiB total capacity; 13.45 GiB already allocated; 9.75 MiB free; 13.70 GiB reserved in total by PyTorch)"
  const total1 = grab(t, new RegExp(String.raw`${SIZE} total capacity`, 'i'));
  if (total1 != null) {
    const allocatedGb = grab(t, new RegExp(String.raw`${SIZE} already allocated`, 'i'));
    const reservedGb = grab(t, new RegExp(String.raw`${SIZE} reserved in total by PyTorch`, 'i'));
    return {
      triedGb,
      totalGb: total1,
      freeGb: grab(t, new RegExp(String.raw`${SIZE} free`, 'i')),
      processInUseGb: null,
      allocatedGb,
      reservedUnallocatedGb: allocatedGb != null && reservedGb != null ? Math.max(0, reservedGb - allocatedGb) : null,
      reservedGb,
      otherProcessesGb: 0,
      format: 'torch1',
    };
  }
  return { triedGb, totalGb: null, freeGb: null, processInUseGb: null, allocatedGb: null, reservedUnallocatedGb: null, reservedGb: null, otherProcessesGb: 0, format: 'unknown' };
}

/** What the plan knows about the job. Every field is optional: the diagnosis says less when it knows less. */
export interface JobFacts {
  /**
   * Training (the default) or inference. Under inference the peak is weights
   * plus KV cache, `footprintGb` is the weights alone and
   * `activationPerSampleGb` is one sequence's KV cache, so the batch arithmetic
   * is shared and only the fixes differ.
   */
  mode?: 'train' | 'inference';
  /** The plan's predicted peak at this batch, GB, before headroom. */
  predictedPeakGb?: number | null;
  /**
   * The plan's conservative peak (`cost.peakGbUpper`), training only, and the
   * multiplier and held-out coverage behind it. When the point estimate fits
   * the card and this does not, the job was borderline: the estimate itself
   * cannot tell a fit from an out-of-memory there.
   */
  predictedUpperGb?: number | null;
  upperK?: number | null;
  upperCoverage?: number | null;
  /** Weights + gradients + optimizer state, GB (weights alone under inference). */
  footprintGb?: number | null;
  /** Activation memory of one sample, GB (one sequence's KV cache under inference). */
  activationPerSampleGb?: number | null;
  batch?: number | null;
  /** Training step at which it failed; 0 or 1 means at the start. */
  step?: number | null;
  /** For the logits check: vocabulary size and tokens per sample. */
  vocabSize?: number | null;
  seqLen?: number | null;
}

export type OomCause =
  | 'too-big-for-card'
  | 'fragmentation'
  | 'other-process'
  | 'large-logits'
  | 'undeclared-memory'
  | 'grows-during-run'
  | 'borderline'
  | 'unknown';

export interface OomFix {
  /** What to change, as an instruction. */
  action: string;
  /** Why this one, with the number behind it. */
  because: string;
  /** Whether it changes what the model computes (quality), not just how. */
  changesTraining: boolean;
}

export interface OomDiagnosis {
  cause: OomCause;
  /** One sentence a person or an agent can act on. */
  summary: string;
  /** The numbers the cause was read from, as sentences. */
  evidence: string[];
  fixes: OomFix[];
  message: OomMessage | null;
  /** Which peak the message was compared with; a fix that `changesTraining` changes the outputs under inference. */
  mode: 'train' | 'inference';
}

/** Reserved-but-unallocated at or above this share of the card, or above the failing request, reads as fragmentation. */
export const FRAGMENTATION_SHARE = 0.1;
/** Other processes holding at least this much is worth naming. */
export const OTHER_PROCESS_GB = 1;
/** Predicted peak at or below this share of the card means the plan says it fits with room. */
export const FITS_WITH_ROOM = 0.85;
/** A single request this large a share of the card is one giant tensor. */
export const GIANT_REQUEST_SHARE = 0.2;
/** The plan's headroom, kept equal to modelPlan's FIT_HEADROOM. */
export const HEADROOM = 1.15;
/** A failure after this many steps is not a start-up failure. */
export const LATE_STEP = 5;

const f2 = (x: number) => (x >= 10 ? x.toFixed(1) : x.toFixed(2));

function batchThatFits(facts: JobFacts, cardGb: number, k = 1): number | null {
  const { footprintGb, activationPerSampleGb } = facts;
  if (footprintGb == null || activationPerSampleGb == null || !(activationPerSampleGb > 0)) return null;
  const b = Math.floor((cardGb / HEADROOM - footprintGb * k) / (activationPerSampleGb * k));
  return b >= 1 ? b : null;
}

/** The fix list for an inference job bigger than its card, least invasive first. */
function inferenceSizeFixes(facts: JobFacts, cardGb: number): OomFix[] {
  const out: OomFix[] = [];
  const b = batchThatFits(facts, cardGb);
  if (b != null && facts.batch != null && b < facts.batch) {
    out.push({
      action: `generate at batch ${b} and run the rest as further batches`,
      because: `${b} is the largest batch whose weights plus KV cache fit ${f2(cardGb)} GB with ${Math.round((HEADROOM - 1) * 100)}% headroom`,
      changesTraining: false,
    });
  }
  if (facts.activationPerSampleGb != null && facts.batch != null && facts.footprintGb != null) {
    const kv = facts.activationPerSampleGb * facts.batch;
    out.push({
      action: 'shorten the prompt or max_new_tokens, or quantize the KV cache to 8 bits',
      because: `the KV cache is ${f2(kv)} GB of the predicted peak and grows with every token kept`,
      changesTraining: false,
    });
  }
  if (facts.footprintGb != null && facts.footprintGb * HEADROOM > cardGb * 0.5) {
    out.push({
      action: 'split the weights across cards (tensor parallel, or device_map="auto")',
      because: `the weights alone are ${f2(facts.footprintGb)} GB, more than half the card`,
      changesTraining: false,
    });
    out.push({
      action: 'load the weights in 8 or 4 bits',
      because: 'halving or quartering the weight bytes is the largest single reduction',
      changesTraining: true,
    });
  }
  return out;
}

/** The fix list for a job that is simply bigger than its card, least invasive first. */
function sizeFixes(facts: JobFacts, cardGb: number): OomFix[] {
  if (facts.mode === 'inference') return inferenceSizeFixes(facts, cardGb);
  const out: OomFix[] = [];
  const b = batchThatFits(facts, cardGb);
  if (b != null && facts.batch != null && b < facts.batch) {
    // The micro-batch must divide the batch, or accumulation changes the
    // effective batch (64 as 39 x 2 is 78), and with it the training.
    let micro = b;
    while (micro > 1 && facts.batch % micro !== 0) micro--;
    const accum = facts.batch / micro;
    out.push({
      action: `batch ${micro} with gradient accumulation of ${accum} steps`,
      because: `${b} is the largest batch whose predicted peak fits ${f2(cardGb)} GB with ${Math.round((HEADROOM - 1) * 100)}% headroom; ${micro} x ${accum} keeps the effective batch at ${facts.batch}`,
      changesTraining: false,
    });
  }
  // Checkpointing only removes activations. When weights, gradients and
  // optimizer state alone do not fit the card it cannot close the gap, and
  // listing it first sends the reader to a fix that recovers a rounding error
  // (xlm-roberta-large on a 4 GB card: 0.04 GB of an 11.3 GB peak).
  if (facts.activationPerSampleGb != null && facts.batch != null && facts.footprintGb != null
    && facts.footprintGb * HEADROOM <= cardGb) {
    const act = facts.activationPerSampleGb * facts.batch;
    out.push({
      action: 'turn on activation (gradient) checkpointing',
      because: `activations are ${f2(act)} GB of the predicted peak at this batch; checkpointing recomputes most of them in the backward pass, at roughly a third more compute`,
      changesTraining: false,
    });
  }
  if (facts.footprintGb != null && facts.footprintGb > cardGb * 0.5) {
    out.push({
      action: 'shard the optimizer state and gradients across cards (FSDP or ZeRO), or use an 8-bit optimizer',
      because: `weights, gradients and optimizer state alone are ${f2(facts.footprintGb)} GB, more than half the card`,
      changesTraining: false,
    });
    out.push({
      action: 'train adapters (LoRA) on a frozen base instead of every weight',
      because: 'the optimizer state then covers the adapters only',
      changesTraining: true,
    });
  }
  return out;
}

export function diagnoseOom(text: string, facts: JobFacts = {}): OomDiagnosis {
  const m = parseOomMessage(text);
  const evidence: string[] = [];
  const card = m?.totalGb ?? null;
  if (m?.triedGb != null) evidence.push(`the failing allocation asked for ${f2(m.triedGb)} GB`);
  if (card != null) evidence.push(`the card has ${f2(card)} GB`);
  if (m?.allocatedGb != null) evidence.push(`${f2(m.allocatedGb)} GB was held by live tensors`);
  if (m?.reservedUnallocatedGb != null) evidence.push(`${f2(m.reservedUnallocatedGb)} GB was reserved by PyTorch but held no tensor`);
  const inference = facts.mode === 'inference';
  if (facts.predictedPeakGb != null) {
    evidence.push(inference
      ? `the plan predicts a ${f2(facts.predictedPeakGb)} GB inference peak at this batch (weights ${f2(facts.footprintGb ?? 0)} GB plus KV cache)`
      : `the plan predicts a ${f2(facts.predictedPeakGb)} GB training peak at this batch`);
  }

  const result = (cause: OomCause, summary: string, fixes: OomFix[]): OomDiagnosis => ({ cause, summary, evidence, fixes, message: m, mode: facts.mode === 'inference' ? 'inference' : 'train' });

  if (!m) {
    return result('unknown', 'This is not a CUDA out-of-memory message, or it has none of the numbers PyTorch prints with one.', []);
  }

  // 1. The plan says the job is bigger than the card: nothing else matters first.
  if (card != null && facts.predictedPeakGb != null && facts.predictedPeakGb * HEADROOM > card) {
    return result(
      'too-big-for-card',
      `The job is bigger than this card: the predicted peak is ${f2(facts.predictedPeakGb)} GB (${f2(facts.predictedPeakGb * HEADROOM)} GB with headroom) on a ${f2(card)} GB card.`,
      sizeFixes(facts, card),
    );
  }

  // 2. Another process holds a real share of the card.
  if (m.otherProcessesGb >= OTHER_PROCESS_GB) {
    evidence.push(`other processes on the card held ${f2(m.otherProcessesGb)} GB`);
    return result(
      'other-process',
      `Another process holds ${f2(m.otherProcessesGb)} GB of this card; the job itself may fit.`,
      [{ action: 'run the job on a card nothing else is using (check nvidia-smi), or stop the other process', because: `${f2(m.otherProcessesGb)} GB is held outside this process`, changesTraining: false }],
    );
  }

  // 3. Fragmentation: the allocator holds free memory it cannot hand out in one piece.
  if (card != null && m.reservedUnallocatedGb != null && m.triedGb != null
    && (m.reservedUnallocatedGb >= m.triedGb || m.reservedUnallocatedGb >= card * FRAGMENTATION_SHARE)) {
    return result(
      'fragmentation',
      `Memory is fragmented: ${f2(m.reservedUnallocatedGb)} GB is reserved and empty, ${m.reservedUnallocatedGb >= m.triedGb ? 'more than' : 'a large share next to'} the ${f2(m.triedGb)} GB request that failed.`,
      [
        { action: 'set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True before the process starts', because: 'it lets the allocator grow segments instead of needing one free block of the requested size', changesTraining: false },
        { action: 'keep tensor shapes steady between steps (pad or bucket sequence lengths)', because: 'varying shapes leave differently sized holes in the cache', changesTraining: false },
      ],
    );
  }

  // 4. One giant request: usually logits over a large vocabulary, or attention scores.
  if (card != null && m.triedGb != null && m.triedGb >= card * GIANT_REQUEST_SHARE) {
    if (facts.vocabSize && facts.seqLen && facts.batch) {
      const logitsGb = (facts.batch * facts.seqLen * facts.vocabSize * 4) / 1e9;
      evidence.push(`fp32 logits for batch ${facts.batch} x ${facts.seqLen} tokens x ${facts.vocabSize} vocabulary are ${f2(logitsGb)} GB`);
      if (logitsGb >= m.triedGb * 0.5) {
        return result(
          'large-logits',
          `The failing ${f2(m.triedGb)} GB request matches the output logits: ${f2(logitsGb)} GB in fp32 over a ${facts.vocabSize.toLocaleString('en-US')}-token vocabulary.`,
          [
            { action: 'compute the loss in chunks over the sequence (chunked or fused cross-entropy, e.g. Liger kernels or Cut Cross-Entropy)', because: 'the full logits tensor is never materialised', changesTraining: false },
            { action: 'compute logits only for the positions the loss uses', because: 'prompt tokens with no label do not need logits', changesTraining: false },
          ],
        );
      }
    }
    return result(
      'undeclared-memory',
      `A single ${f2(m.triedGb)} GB request, ${Math.round((m.triedGb / card) * 100)}% of the card, failed. That is one very large tensor: typically attention scores under eager attention, logits over a large vocabulary, or an unusually long sample.`,
      [
        { action: 'use SDPA or flash attention instead of eager attention', because: 'they do not store the full attention-score matrix for backward', changesTraining: false },
        { action: 'cap or bucket the sequence length, and check the longest sample in the dataset', because: 'one long sample sets the size of that tensor', changesTraining: false },
      ],
    );
  }

  // 5. Borderline: the point estimate fits with headroom, the conservative
  // peak does not. At that distance the estimate cannot separate a fit from an
  // out-of-memory, so blaming undeclared memory would be a guess.
  // A job that ran several steps first fits at the start, whatever the bound
  // says; that one is the next branch's "grew during the run".
  if (!inference && card != null && facts.predictedPeakGb != null && facts.predictedUpperGb != null
    && facts.predictedUpperGb * HEADROOM > card && !(facts.step != null && facts.step > LATE_STEP)) {
    const k = facts.upperK ?? facts.predictedUpperGb / facts.predictedPeakGb;
    const cov = facts.upperCoverage != null ? `${Math.round(facts.upperCoverage * 100)}% of held-out measured runs peaked at or under it` : 'the conservative estimate';
    evidence.push(`the conservative peak is ${f2(facts.predictedUpperGb)} GB (${f2(facts.predictedUpperGb * HEADROOM)} GB with headroom): ${cov}`);
    const fixes: OomFix[] = [];
    const b = batchThatFits(facts, card, k);
    if (b != null && facts.batch != null && b < facts.batch) {
      let micro = b;
      while (micro > 1 && facts.batch % micro !== 0) micro--;
      const accum = facts.batch / micro;
      fixes.push({
        action: `batch ${micro} with gradient accumulation of ${accum} steps`,
        because: `${b} is the largest batch whose conservative peak fits ${f2(card)} GB with ${Math.round((HEADROOM - 1) * 100)}% headroom; ${micro} x ${accum} keeps the effective batch at ${facts.batch}`,
        changesTraining: false,
      });
    }
    fixes.push({
      action: 'measure one step before the full run: log torch.cuda.max_memory_allocated() after the first optimizer step',
      because: 'at the edge of a card the estimate is a fit check, not a precise number; one measured step settles it',
      changesTraining: false,
    });
    return result(
      'borderline',
      `The job was borderline on this card: the predicted peak of ${f2(facts.predictedPeakGb)} GB fits ${f2(card)} GB with headroom, but the conservative peak of ${f2(facts.predictedUpperGb)} GB does not. This out-of-memory is inside the estimate's own error, not evidence of memory the model does not declare.`,
      fixes,
    );
  }

  // 6. The plan says it fits with room, so something the graph does not declare is holding memory.
  if (card != null && facts.predictedPeakGb != null && facts.predictedPeakGb <= card * FITS_WITH_ROOM) {
    const late = facts.step != null && facts.step > LATE_STEP;
    return result(
      late ? 'grows-during-run' : 'undeclared-memory',
      late
        ? `The plan says ${f2(facts.predictedPeakGb)} GB fits this ${f2(card)} GB card, and the job ran ${facts.step} steps first: memory grew during the run, from a leak or from a longer batch.`
        : `The plan says ${f2(facts.predictedPeakGb)} GB fits this ${f2(card)} GB card, so the job holds memory the model does not declare: an evaluation pass, a second model, eager attention, or a longer sequence than planned.`,
      late
        ? [
          { action: 'log torch.cuda.max_memory_allocated() each step and look for a steady climb', because: 'a climb is a leak (tensors kept across steps, e.g. a loss appended without .item()); a jump is one long batch', changesTraining: false },
          { action: 'check the longest sample in the dataset and cap or bucket it', because: 'a data-dependent spike appears at the step that draws it', changesTraining: false },
        ]
        : inference
          ? [
            { action: 'run generation under torch.inference_mode() (or torch.no_grad())', because: 'without it every forward keeps activations for a backward pass that never comes', changesTraining: false },
            { action: 'confirm the prompt length, max_new_tokens and batch match what was planned', because: 'the KV cache grows with all three', changesTraining: false },
          ]
          : [
            { action: 'run the eval pass under torch.no_grad() and with its own smaller batch', because: 'evaluation at the training batch can need more than training does', changesTraining: false },
            { action: 'confirm the sequence length and attention implementation match what was planned', because: 'both multiply activation memory', changesTraining: false },
          ],
    );
  }

  return result(
    'unknown',
    facts.predictedPeakGb == null
      ? 'The message alone does not say why. Give the model, batch and sequence length so the predicted peak can be compared with the card.'
      : 'The predicted peak is close to the card; small differences in what the run holds decide it.',
    card != null ? sizeFixes(facts, card) : [],
  );
}

/** The plain-text rendering `npx neurarch oom` prints and the MCP `diagnose_oom` tool returns. */
export function renderOomText(d: OomDiagnosis): string {
  const L = [`cause    ${d.cause}`, '', d.summary, ''];
  if (d.evidence.length) L.push('read from', ...d.evidence.map(e => `  - ${e}`), '');
  if (d.fixes.length) {
    L.push('fixes, least invasive first');
    const changes = d.mode === 'inference' ? '  (changes the model\'s outputs)' : '  (changes what is trained)';
    d.fixes.forEach((f, i) => L.push(`  ${i + 1}. ${f.action}${f.changesTraining ? changes : ''}`, `     ${f.because}`));
  }
  return L.join('\n') + '\n';
}
