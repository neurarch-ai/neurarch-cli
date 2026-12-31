/**
 * configDataFit: does the data this job will feed the model fit what the
 * model's config says it accepts?
 *
 * The failures this catches are the expensive kind of crash: the job is
 * admitted, waits its turn, gets the reservation, loads the weights, and only
 * then indexes past a table. A sequence longer than a learned position table,
 * a tokenizer with more ids than the embedding has rows, or a label id past the
 * classifier head all raise on the first batch, and on a GPU the label case is
 * an opaque device-side assert rather than a sentence. Every one of them is
 * readable from the config before anything is reserved.
 *
 * Two inputs, both plain data:
 *   - `ModelInputContract`: what the model accepts, read from the graph and,
 *     where the graph does not carry it, from the Hugging Face config. The
 *     reconstructed graph has no classification head, so the label count only
 *     comes from a config whose `architectures` names a classification head;
 *     `num_labels` is 2 in every config whether or not it means anything.
 *   - `DataSpec`: what the caller says the data is. Nothing here reads a
 *     dataset; a field the caller did not state is not checked, and the result
 *     lists which checks ran so "no findings" is never read as "all checked".
 *
 * Severity is `block` only where the job cannot run: an index past a table.
 * Past a rotary model's trained context the job runs and quality is the open
 * question, so that is a `warn`, and so is a head with more labels than the
 * data uses.
 */
import type { ModelArchitecture } from '../types';

export interface ModelInputContract {
  /** Rows in the token embedding: the largest token id is vocabSize - 1. */
  vocabSize: number | null;
  /** The longest sequence the position scheme covers. */
  maxPositions: number | null;
  /** `learned`: a lookup table, so one position past it is an IndexError.
   *  `buffer`: a fixed sinusoidal buffer of that length; a longer sequence
   *  fails the add, so it is as hard a limit as a table.
   *  `rotary`: computed, so it runs past the trained length and degrades.
   *  `declared`: the config states a length and the graph shows no scheme. */
  positionKind: 'learned' | 'buffer' | 'rotary' | 'declared' | null;
  /** Labels the classification head emits; null when there is no head we can see. */
  numLabels: number | null;
  /** Image side a vision model's position table was built for. */
  imageSize: number | null;
  /** Input channels for an image model. */
  channels: number | null;
  /** Where each field came from, so a finding can say what it compared against. */
  source: Partial<Record<'vocabSize' | 'maxPositions' | 'numLabels' | 'imageSize' | 'channels', string>>;
}

export interface DataSpec {
  /** Longest sequence, in tokens, the job feeds the model. */
  seqLen?: number;
  /** The tokenizer's size, special and added tokens included (`len(tokenizer)`). */
  tokenizerSize?: number;
  /** Distinct labels in the training data. */
  numClasses?: number;
  /** Image side length the data loader produces. */
  imageSize?: number;
  /** Image channels the data loader produces. */
  channels?: number;
}

export interface DataFitFinding {
  rule: 'seq-over-positions' | 'seq-over-context' | 'tokenizer-over-vocab' | 'labels-over-head' | 'labels-under-head' | 'image-size-mismatch' | 'channels-mismatch';
  severity: 'block' | 'warn';
  title: string;
  detail: string;
  fix: string;
}

export interface DataFitReport {
  /** The checks that had both sides and ran. */
  checked: string[];
  /** The checks a stated field could not be compared, and why. */
  skipped: Array<{ check: string; reason: string }>;
  findings: DataFitFinding[];
  contract: ModelInputContract;
}

const CLASSIFIER_ARCH = /For(Sequence|Token|Image|Audio|MultipleChoice)Classification$/;

const posInt = (v: unknown): number | null => {
  const n = typeof v === 'string' && v.trim() !== '' ? Number(v) : v;
  return typeof n === 'number' && Number.isInteger(n) && n > 0 ? n : null;
};

/**
 * What the model accepts. `config` is the Hugging Face config when there is
 * one; a graph posted to `/api/v1/check` has none and gets the graph's fields.
 */
export function inputContractOf(model: ModelArchitecture, config?: Record<string, unknown> | null): ModelInputContract {
  const comps = (model.components ?? []) as Array<{ type: string; params?: Record<string, unknown> }>;
  const first = (t: string) => comps.find(c => c.type === t);
  const source: ModelInputContract['source'] = {};

  const emb = first('embedding');
  // HF-converted graphs say vocabSize; the app's templates say numEmbeddings
  // (torch.nn.Embedding's own name). Both are the row count.
  const vocabSize = posInt(emb?.params?.vocabSize) ?? posInt(emb?.params?.numEmbeddings);
  if (vocabSize != null) source.vocabSize = 'the token embedding';

  const patch = first('patchEmbed');
  const learned = first('learnedPositionalEmbedding');
  const sinusoidal = first('positionalEncoding');
  let maxPositions: number | null = null;
  let positionKind: ModelInputContract['positionKind'] = null;
  // A vision model's position table counts patches, not tokens; its limit is
  // the image size below, and comparing it to a sequence length is a category error.
  if (!patch) {
    if (learned && posInt(learned.params?.maxLen) != null) {
      maxPositions = posInt(learned.params?.maxLen);
      positionKind = 'learned';
      source.maxPositions = 'the learned position table';
    } else if (sinusoidal && posInt(sinusoidal.params?.maxLen) != null) {
      maxPositions = posInt(sinusoidal.params?.maxLen);
      positionKind = 'buffer';
      source.maxPositions = 'the positional encoding buffer';
    } else if (posInt(emb?.params?.maxSeqLen) != null) {
      maxPositions = posInt(emb?.params?.maxSeqLen);
      positionKind = comps.some(c => c.type === 'rope') ? 'rotary' : 'declared';
      source.maxPositions = positionKind === 'rotary' ? 'max_position_embeddings (rotary)' : 'the declared maximum length';
    }
  }

  let imageSize: number | null = null;
  let channels: number | null = null;
  if (patch) {
    imageSize = posInt(patch.params?.imgSize);
    channels = posInt(patch.params?.inChans);
    if (imageSize != null) source.imageSize = 'the patch embedding';
    if (channels != null) source.channels = 'the patch embedding';
  } else if (!emb) {
    // A conv net with a [C, H, W] input (batchless, by convention).
    const shape = (first('input')?.params?.shape ?? null) as unknown;
    if (Array.isArray(shape) && shape.length === 3 && shape.every(x => posInt(x) != null)) {
      channels = shape[0] as number;
      source.channels = 'the input shape';
    }
  }

  let numLabels: number | null = null;
  const archs = Array.isArray(config?.architectures) ? (config!.architectures as unknown[]).map(String) : [];
  if (archs.some(a => CLASSIFIER_ARCH.test(a))) {
    const id2label = config?.id2label;
    numLabels = id2label && typeof id2label === 'object' ? Object.keys(id2label).length || null : posInt(config?.num_labels);
    if (numLabels != null) source.numLabels = `the ${archs.find(a => CLASSIFIER_ARCH.test(a))} head`;
  } else if (!emb) {
    // A graph that ends in a Linear (template CNNs, MLPs): its width is the head.
    const tail = [...comps].reverse().find(c => !['output', 'softmax', 'dropout', 'flatten', 'activation', 'relu'].includes(c.type));
    if (tail?.type === 'linear' && posInt(tail.params?.outFeatures) != null) {
      numLabels = posInt(tail.params?.outFeatures);
      source.numLabels = 'the final Linear';
    }
  }

  return { vocabSize, maxPositions, positionKind, numLabels, imageSize, channels, source };
}

/** Reads a `{ seq_len, tokenizer_size, num_classes, image_size, channels }`
 *  body (snake or camel case). Returns an error string for a present field
 *  that is not a positive integer, so a typo is refused rather than ignored. */
export function readDataSpec(raw: unknown): DataSpec | { error: string } {
  if (raw == null || typeof raw !== 'object') return { error: '`data` must be an object.' };
  const r = raw as Record<string, unknown>;
  const fields: Array<[keyof DataSpec, string[]]> = [
    ['seqLen', ['seq_len', 'seqLen']],
    ['tokenizerSize', ['tokenizer_size', 'tokenizerSize', 'vocab_size']],
    ['numClasses', ['num_classes', 'numClasses', 'num_labels']],
    ['imageSize', ['image_size', 'imageSize']],
    ['channels', ['channels', 'num_channels']],
  ];
  const out: DataSpec = {};
  for (const [key, names] of fields) {
    const name = names.find(n => r[n] != null);
    if (!name) continue;
    const v = posInt(r[name]);
    if (v == null) return { error: `\`data.${name}\` must be a positive integer.` };
    out[key] = v;
  }
  return out;
}

export function checkDataFit(contract: ModelInputContract, data: DataSpec): DataFitReport {
  const checked: string[] = [];
  const skipped: DataFitReport['skipped'] = [];
  const findings: DataFitFinding[] = [];
  const c = contract;

  if (data.seqLen != null) {
    if (c.maxPositions == null) {
      skipped.push({ check: 'sequence length', reason: c.imageSize != null ? 'a vision model: its position table is checked against the image size' : 'the model declares no maximum length' });
    } else {
      checked.push('sequence length');
      if (data.seqLen > c.maxPositions) {
        if (c.positionKind === 'learned' || c.positionKind === 'buffer') {
          findings.push({
            rule: 'seq-over-positions', severity: 'block',
            title: `Sequences of ${data.seqLen} tokens are longer than the ${c.maxPositions}-row position ${c.positionKind === 'learned' ? 'table' : 'buffer'}`,
            detail: c.positionKind === 'learned'
              ? `Position ids past ${c.maxPositions - 1} index outside a learned table, so the first batch that long raises an IndexError (a device-side assert on GPU) after the reservation is taken.`
              : `The encoding is a precomputed ${c.maxPositions}-row buffer, so adding it to a longer sequence fails on shape at the first batch that long, after the reservation is taken.`,
            fix: `Truncate or chunk to ${c.maxPositions} tokens, or pick a model whose context covers ${data.seqLen}.`,
          });
        } else {
          findings.push({
            rule: 'seq-over-context', severity: 'warn',
            title: `Sequences of ${data.seqLen} tokens are past the model's ${c.maxPositions}-token context`,
            detail: c.positionKind === 'rotary'
              ? 'Rotary positions are computed, so the job runs; quality past the trained length is not something the config can vouch for, and attention memory grows with the length.'
              : 'The config declares this as the longest input; past it, behaviour depends on the implementation.',
            fix: c.positionKind === 'rotary' ? 'Set rope_scaling for the longer context, or truncate to the trained length.' : `Truncate to ${c.maxPositions} tokens.`,
          });
        }
      }
    }
  }

  if (data.tokenizerSize != null) {
    if (c.vocabSize == null) skipped.push({ check: 'tokenizer size', reason: 'the model has no token embedding' });
    else {
      checked.push('tokenizer size');
      if (data.tokenizerSize > c.vocabSize) {
        findings.push({
          rule: 'tokenizer-over-vocab', severity: 'block',
          title: `The tokenizer has ${data.tokenizerSize} ids and the embedding has ${c.vocabSize} rows`,
          detail: `Any of the ${data.tokenizerSize - c.vocabSize} ids past ${c.vocabSize - 1} indexes outside the embedding. The usual cause is special tokens added to the tokenizer without resizing the model.`,
          fix: 'Call model.resize_token_embeddings(len(tokenizer)) before training, and budget for the new rows.',
        });
      }
    }
  }

  if (data.numClasses != null) {
    if (c.numLabels == null) skipped.push({ check: 'label count', reason: 'no classification head is visible in the config or the graph' });
    else {
      checked.push('label count');
      if (data.numClasses > c.numLabels) {
        findings.push({
          rule: 'labels-over-head', severity: 'block',
          title: `The data has ${data.numClasses} labels and ${c.source.numLabels ?? 'the head'} emits ${c.numLabels}`,
          detail: `A label id of ${c.numLabels} or more is out of range for the loss, which on GPU is a device-side assert with no line number.`,
          fix: `Load with num_labels=${data.numClasses} (and ignore_mismatched_sizes=True for a pretrained head).`,
        });
      } else if (data.numClasses < c.numLabels) {
        findings.push({
          rule: 'labels-under-head', severity: 'warn',
          title: `The data has ${data.numClasses} labels and the head emits ${c.numLabels}`,
          detail: 'It runs; the extra outputs are never a target, which is usually a head left over from a different task.',
          fix: `Load with num_labels=${data.numClasses} if the head is meant for this data.`,
        });
      }
    }
  }

  if (data.imageSize != null) {
    if (c.imageSize == null) skipped.push({ check: 'image size', reason: 'the model has no fixed image size (no patch position table)' });
    else {
      checked.push('image size');
      if (data.imageSize !== c.imageSize) {
        findings.push({
          rule: 'image-size-mismatch', severity: 'block',
          title: `Images are ${data.imageSize}px and the position table was built for ${c.imageSize}px`,
          detail: 'The patch count no longer matches the learned position table, so the forward pass raises on the first batch.',
          fix: `Resize to ${c.imageSize}px, or pass interpolate_pos_encoding=True where the model supports it.`,
        });
      }
    }
  }

  if (data.channels != null) {
    if (c.channels == null) skipped.push({ check: 'channels', reason: 'the model states no input channels' });
    else {
      checked.push('channels');
      if (data.channels !== c.channels) {
        findings.push({
          rule: 'channels-mismatch', severity: 'block',
          title: `Images have ${data.channels} channel${data.channels === 1 ? '' : 's'} and the first layer expects ${c.channels}`,
          detail: 'The first convolution or patch projection has a fixed input-channel count; a mismatch raises on the first batch.',
          fix: data.channels === 1 && c.channels === 3 ? 'Repeat the grey channel to three in the transform.' : `Convert the images to ${c.channels} channels.`,
        });
      }
    }
  }

  return { checked, skipped, findings, contract };
}
