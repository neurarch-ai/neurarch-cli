/**
 * Which line a finding is reported on.
 *
 * GitHub shows a code scanning alert on a pull request only when its line is
 * in the diff and was added or edited. Our findings are about a whole launch
 * (a TP degree against the head count, a peak against a card), so a result
 * anchored to line 1 of an unchanged file would be correct and invisible. The
 * order here, for a finding from a run checked from `path`:
 *
 * 1. a changed line in that file that names the flag or key the rule is about
 *    (`--tp`, `tensor_parallel_size`, `--max-model-len`, the model id);
 * 2. any changed line in that file: the change touched the launch, and the
 *    finding is about the launch;
 * 3. the line that names the flag or key, changed or not;
 * 4. the line that names the model;
 * 5. line 1.
 *
 * Without a changed-lines list, steps 1 and 2 do not exist.
 */

/** Flags and config keys per rule family, as they appear in launch scripts and recipes. */
const KEYS: Array<[RegExp, string[]]> = [
  [/(^|\/)tp-|tensor/, ['--tp', '-tp', '--tensor-parallel-size', 'tensor_parallel_size', 'tensor_model_parallel_size', '--tp-size', 'tp_size', 'tp:']],
  [/(^|\/)(pp-|layers-per-stage|interleaved|pipeline|stage-|uneven-default-split|tied-head)/, ['--pp', '-pp', '--pipeline-parallel-size', 'pipeline_parallel_size', 'pipeline_model_parallel_size', 'pp_size', 'pp:', '--layers']],
  [/(^|\/)(ep-|moe-)/, ['--ep', '--expert-parallel-size', '--enable-expert-parallel', 'expert_parallel_size', 'expert_model_parallel_size', 'ep_size', 'ep:']],
  [/(^|\/)cp-/, ['--cp', '--context-parallel-size', 'context_parallel_size', 'cp:']],
  [/(^|\/)(world|gpus-idle|dp-)/, ['--gpus', '--nodes', '--ntasks', '--gres', 'gpus:', 'num_nodes', 'accelerators', '--dp', 'data_parallel_size']],
  [/batch/, ['--global-batch', 'global_batch_size', '--micro', 'micro_batch_size', 'per_device_train_batch_size', 'batch', 'gradient_accumulation_steps']],
  [/(^|\/)(context-|rope-|seq-over)/, ['--max-model-len', 'max_model_len', '--context-length', '--ctx-size', '-c ', 'max_position_embeddings', 'seq_len', 'max_seq_length', '--seq-len', 'rope_scaling']],
  [/(quant|bf16|dtype)/, ['--quantization', '-q ', '--dtype', 'torch_dtype', 'quantization', 'load_in_']],
  [/(template|tool|reasoning)/, ['--chat-template', '--tool-call-parser', '--reasoning-parser', '--enable-auto-tool-choice', 'chat_template']],
  [/sampler/, ['temperature', 'top_p', 'top_k', '--sampling', 'generation_config']],
  [/(memory|kv-|weights-over)/, ['--gpu-memory-utilization', '--mem-fraction-static', '--gres', 'accelerators', '--gpu', 'gpu:', 'batch', '--max-num-seqs']],
  [/tokenizer/, ['tokenizer', 'vocab_size', 'added_tokens']],
  [/labels/, ['num_labels', 'label', 'classes']],
  [/(image|channels)/, ['image_size', 'num_channels', 'channels', 'resolution']],
  [/card-not-allowed/, ['--gres', 'accelerators', '--gpu', 'gpu:', 'instance_type']],
  [/engine/, ['vllm', 'sglang', 'llama-server', 'llama.cpp']],
  [/(max-cost|max-params)/, ['--data', 'hours', 'model', 'num_train_epochs']],
];

export function keysFor(rule: string): string[] {
  const out: string[] = [];
  for (const [re, keys] of KEYS) if (re.test(rule)) out.push(...keys);
  return out;
}

export type ChangedLines = Map<string, Set<number>>;

/**
 * Changed lines, from either a unified diff (`git diff -U0 origin/main...HEAD`)
 * or a spec `path:3-5,9 other/path:12`. Paths are repo-relative; `b/` from a
 * git diff header is stripped.
 */
export function parseChangedLines(input: string): ChangedLines {
  const out: ChangedLines = new Map();
  const add = (p: string, a: number, b: number) => {
    if (!out.has(p)) out.set(p, new Set());
    for (let i = a; i <= b; i++) out.get(p)!.add(i);
  };
  if (/^(diff --git |--- |\+\+\+ )/m.test(input)) {
    let file: string | null = null;
    for (const line of input.split(/\r?\n/)) {
      const f = /^\+\+\+ (?:b\/)?(.+?)\s*$/.exec(line);
      if (f) { file = f[1] === '/dev/null' ? null : f[1]; continue; }
      const h = /^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@/.exec(line);
      if (h && file) {
        const start = Number(h[1]);
        const count = h[2] == null ? 1 : Number(h[2]);
        if (count > 0) add(file, start, start + count - 1);
      }
    }
    return out;
  }
  for (const part of input.split(/[\s;]+/).filter(Boolean)) {
    const m = /^(.+):([\d,-]+)$/.exec(part);
    if (!m) continue;
    for (const r of m[2].split(',').filter(Boolean)) {
      const [a, b] = r.split('-').map(Number);
      if (Number.isInteger(a)) add(m[1], a, Number.isInteger(b) ? b : a);
    }
  }
  return out;
}

export interface Anchor { line: number; why: 'changed-names-key' | 'changed' | 'names-key' | 'names-model' | 'top' }

export function anchorLine(rule: string, model: string | undefined, text: string | undefined, changed?: Set<number>): Anchor {
  if (!text) return { line: 1, why: 'top' };
  const lines = text.split(/\r\n|\r|\n/);
  const keys = keysFor(rule).map((k) => k.toLowerCase());
  const waiverLine = (l: string) => /neurarch-ignore/i.test(l);
  const namesKey = (l: string) => { const s = l.toLowerCase(); return !waiverLine(l) && keys.some((k) => s.includes(k)); };
  const namesModel = (l: string) => !!model && !waiverLine(l) && l.includes(model);
  const idx = (pred: (l: string, n: number) => boolean) => { const i = lines.findIndex((l, i) => pred(l, i + 1)); return i < 0 ? null : i + 1; };
  if (changed?.size) {
    const a = idx((l, n) => changed.has(n) && namesKey(l)) ?? idx((l, n) => changed.has(n) && namesModel(l));
    if (a) return { line: a, why: 'changed-names-key' };
    const b = [...changed].filter((n) => n >= 1 && n <= lines.length).sort((x, y) => x - y)[0];
    if (b) return { line: b, why: 'changed' };
  }
  const c = keys.length ? idx((l) => namesKey(l)) : null;
  if (c) return { line: c, why: 'names-key' };
  const d = idx((l) => namesModel(l));
  if (d) return { line: d, why: 'names-model' };
  return { line: 1, why: 'top' };
}
