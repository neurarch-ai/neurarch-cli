import { describe, it, expect } from 'vitest';
import { runAdvisorRules, getComponentIssueSeverity } from './architectureAdvisor';
import type { ModelArchitecture, MLComponent, ComponentConnection } from '@/types';

const comp = (id: string, type: any, params: Record<string, any> = {}): MLComponent =>
  ({ id, type, name: id, position: { x: 0, y: 0 }, params, inputs: [], outputs: [] });
const conn = (from: string, to: string): ComponentConnection =>
  ({ id: `c-${from}-${to}`, from, to, fromPort: 'bottom', toPort: 'top' });

const model = (components: MLComponent[], connections: ComponentConnection[] = []): ModelArchitecture =>
  ({ id: 'm', name: 'M', components, connections, groups: [] });

describe('advice about the training loop is said once, not once per layer', () => {
  const moe = (id: string) => comp(id, 'moeLayer', { embedDim: 512, numExperts: 8, topK: 2 });

  it('reports one MoE finding for a graph with four of them', () => {
    const issues = runAdvisorRules(model([
      comp('in', 'input', { shape: [1, 128] }),
      moe('moe_1'), moe('moe_2'), moe('moe_3'), moe('moe_4'),
      comp('out', 'output'),
    ], [
      conn('in', 'moe_1'), conn('moe_1', 'moe_2'), conn('moe_2', 'moe_3'),
      conn('moe_3', 'moe_4'), conn('moe_4', 'out'),
    ]));
    const hits = issues.filter(i => i.ruleId === 'moe-no-aux-loss');
    expect(hits).toHaveLength(1);
    // The canvas still highlights every layer the advice covers.
    expect(hits[0].affectedIds).toEqual(['moe_1', 'moe_2', 'moe_3', 'moe_4']);
    expect(hits[0].title).toContain('4 MoE layers');
  });

  it('names the layer when there is only one', () => {
    const issues = runAdvisorRules(model([
      comp('in', 'input', { shape: [1, 128] }), moe('router'), comp('out', 'output'),
    ], [conn('in', 'router'), conn('router', 'out')]));
    const hits = issues.filter(i => i.ruleId === 'moe-no-aux-loss');
    expect(hits).toHaveLength(1);
    expect(hits[0].title).toContain('"router"');
  });
});

describe('positional encodings on separate towers are not duplicates', () => {
  // Counting PE layers flagged CLIP (vision tower + text tower) and Whisper
  // (encoder + decoder), which are correct architectures. A rule that fires on
  // those teaches people to dismiss the advisor, so it asks whether one PE can
  // reach the other instead.
  const pe = (id: string) => comp(id, 'positionalEncoding', { maxLen: 64, embedDim: 32 });

  it('stays quiet when each branch positions its own stream', () => {
    const issues = runAdvisorRules(model([
      comp('img', 'input', { shape: [3, 32, 32] }),
      comp('txt', 'input', { shape: [1, 64] }),
      pe('vis_pos'), pe('txt_pos'),
      comp('fuse', 'concatenate'),
      comp('out', 'output'),
    ], [
      conn('img', 'vis_pos'), conn('txt', 'txt_pos'),
      conn('vis_pos', 'fuse'), conn('txt_pos', 'fuse'), conn('fuse', 'out'),
    ]));
    expect(issues.some(i => i.ruleId === 'duplicate-positional-encoding')).toBe(false);
  });

  it('still flags two schemes stacked on one stream', () => {
    const issues = runAdvisorRules(model([
      comp('in', 'input', { shape: [1, 64] }),
      pe('abs_pos'),
      comp('attn', 'multiHeadAttention', { embedDim: 32, numHeads: 4 }),
      comp('rot', 'rope', { headDim: 8 }),
      comp('out', 'output'),
    ], [conn('in', 'abs_pos'), conn('abs_pos', 'attn'), conn('attn', 'rot'), conn('rot', 'out')]));
    const hit = issues.find(i => i.ruleId === 'duplicate-positional-encoding');
    expect(hit).toBeDefined();
    expect(hit!.affectedIds).toEqual(['abs_pos', 'rot']);
  });

  it('says nothing about a graph with one positional encoding', () => {
    const issues = runAdvisorRules(model([
      comp('in', 'input', { shape: [1, 64] }), pe('pos'), comp('out', 'output'),
    ], [conn('in', 'pos'), conn('pos', 'out')]));
    expect(issues.some(i => i.ruleId === 'duplicate-positional-encoding')).toBe(false);
  });
});

describe('runAdvisorRules', () => {
  it('returns no issues for an empty model', () => {
    expect(runAdvisorRules(model([]))).toEqual([]);
  });

  it('flags a graph with components but no Input node', () => {
    const issues = runAdvisorRules(model([comp('fc', 'linear', { inFeatures: 8, outFeatures: 8 })]));
    expect(issues.some(i => i.ruleId === 'no-input-node')).toBe(true);
  });

  it('flags a multi-node graph with no Output node', () => {
    const issues = runAdvisorRules(model([
      comp('in', 'input', { shape: [8] }),
      comp('fc', 'linear', { inFeatures: 8, outFeatures: 8 }),
    ], [conn('in', 'fc')]));
    expect(issues.some(i => i.ruleId === 'no-output-node')).toBe(true);
  });

  it('a well-formed input→linear→output graph raises no structural errors', () => {
    const issues = runAdvisorRules(model([
      comp('in', 'input', { shape: [8] }),
      comp('fc', 'linear', { inFeatures: 8, outFeatures: 4 }),
      comp('out', 'output'),
    ], [conn('in', 'fc'), conn('fc', 'out')]));
    expect(issues.some(i => i.ruleId === 'no-input-node')).toBe(false);
    expect(issues.some(i => i.ruleId === 'no-output-node')).toBe(false);
  });

  it('every issue carries the fields the canvas relies on', () => {
    const issues = runAdvisorRules(model([comp('fc', 'linear', { inFeatures: 8, outFeatures: 8 })]));
    for (const i of issues) {
      expect(i.ruleId).toBeTruthy();
      expect(['error', 'warning', 'info']).toContain(i.severity);
      expect(['structure', 'ordering', 'pattern', 'performance']).toContain(i.category);
      expect(Array.isArray(i.affectedIds)).toBe(true);
    }
  });

  it('never throws on a malformed graph (defensive per-rule try/catch)', () => {
    const weird = model([
      { id: 'x', type: 'linear', name: 'x', position: { x: 0, y: 0 }, params: null as any, inputs: [], outputs: [] },
    ], [conn('x', 'nonexistent')]);
    expect(() => runAdvisorRules(weird)).not.toThrow();
  });
});

describe('getComponentIssueSeverity', () => {
  it('returns the worst severity affecting a component, error winning', () => {
    const issues = [
      { id: '1', ruleId: 'r1', severity: 'info' as const, category: 'structure' as const, title: '', message: '', affectedIds: ['a'] },
      { id: '2', ruleId: 'r2', severity: 'error' as const, category: 'structure' as const, title: '', message: '', affectedIds: ['a'] },
      { id: '3', ruleId: 'r3', severity: 'warning' as const, category: 'structure' as const, title: '', message: '', affectedIds: ['b'] },
    ];
    expect(getComponentIssueSeverity('a', issues)).toBe('error');
    expect(getComponentIssueSeverity('b', issues)).toBe('warning');
    expect(getComponentIssueSeverity('c', issues)).toBeNull();
  });
});

describe('one-click fixes (AdvisorFix)', () => {
  it('gqa-head-mismatch carries an update-params fix snapping numKVHeads to a divisor', () => {
    const issues = runAdvisorRules(model([
      comp('in', 'input', { shape: [1, 64] }),
      comp('gqa', 'groupedQueryAttention', { embedDim: 256, numHeads: 8, numKVHeads: 5 }),
      comp('out', 'output'),
    ], [conn('in', 'gqa'), conn('gqa', 'out')]));
    const issue = issues.find(i => i.ruleId === 'gqa-head-mismatch');
    expect(issue?.fix?.kind).toBe('update-params');
    const params = (issue!.fix as { params: Record<string, unknown> }).params;
    expect(8 % (params.numKVHeads as number)).toBe(0);
  });

  it('linear-after-conv carries an insert-on-connection flatten fix', () => {
    const issues = runAdvisorRules(model([
      comp('in', 'input', { shape: [1, 3, 32, 32] }),
      comp('cv', 'conv2d', { inChannels: 3, outChannels: 8, kernelSize: 3 }),
      comp('fc', 'linear', { inFeatures: 8, outFeatures: 2 }),
      comp('out', 'output'),
    ], [conn('in', 'cv'), conn('cv', 'fc'), conn('fc', 'out')]));
    const issue = issues.find(i => i.ruleId === 'linear-after-conv-no-flatten');
    expect(issue?.fix?.kind).toBe('insert-on-connection');
    expect((issue!.fix as { componentType: string }).componentType).toBe('flatten');
    expect((issue!.fix as { connectionId: string }).connectionId).toBe('c-cv-fc');
  });

  it('output-activation carries a delete-component fix for the softmax', () => {
    const issues = runAdvisorRules(model([
      comp('in', 'input', { shape: [1, 8] }),
      comp('fc', 'linear', { inFeatures: 8, outFeatures: 2 }),
      comp('sm', 'softmax'),
      comp('out', 'output'),
    ], [conn('in', 'fc'), conn('fc', 'sm'), conn('sm', 'out')]));
    const issue = issues.find(i => i.ruleId === 'output-activation');
    expect(issue?.fix?.kind).toBe('delete-component');
    expect((issue!.fix as { componentId: string }).componentId).toBe('sm');
  });

  it('full-mha-serving-cost fires on an LLM-scale full-MHA stack', () => {
    const attn = Array.from({ length: 8 }, (_, i) =>
      comp(`attn${i}`, 'multiHeadAttention', { embedDim: 4096, numHeads: 32 }));
    const conns = attn.slice(1).map((l, i) => conn(`attn${i}`, l.id));
    const issues = runAdvisorRules(model(
      [comp('in', 'input', { shape: [1, 128] }), ...attn, comp('out', 'output')],
      [conn('in', 'attn0'), ...conns, conn('attn7', 'out')]));
    const issue = issues.find(i => i.ruleId === 'full-mha-serving-cost');
    expect(issue).toBeTruthy();
    expect(issue!.severity).toBe('info');
    expect(issue!.message).toMatch(/grouped-query|MLA/i);
    expect(issue!.affectedIds).toHaveLength(8);
  });

  it('does NOT fire on a toy transformer (too small / too shallow)', () => {
    const attn = Array.from({ length: 2 }, (_, i) =>
      comp(`attn${i}`, 'multiHeadAttention', { embedDim: 512, numHeads: 8 }));
    const conns = attn.slice(1).map((l, i) => conn(`attn${i}`, l.id));
    const issues = runAdvisorRules(model(
      [comp('in', 'input', { shape: [1, 128] }), ...attn, comp('out', 'output')],
      [conn('in', 'attn0'), ...conns, conn('attn1', 'out')]));
    expect(issues.some(i => i.ruleId === 'full-mha-serving-cost')).toBe(false);
  });

  it('does NOT fire when the model already uses reduced GQA', () => {
    const attn = Array.from({ length: 8 }, (_, i) =>
      comp(`attn${i}`, 'groupedQueryAttention', { embedDim: 4096, numHeads: 32, numKVHeads: 8 }));
    const conns = attn.slice(1).map((l, i) => conn(`attn${i}`, l.id));
    const issues = runAdvisorRules(model(
      [comp('in', 'input', { shape: [1, 128] }), ...attn, comp('out', 'output')],
      [conn('in', 'attn0'), ...conns, conn('attn7', 'out')]));
    expect(issues.some(i => i.ruleId === 'full-mha-serving-cost')).toBe(false);
  });

  it('fixes are only attached where deterministic (deep-no-residual stays prose-only)', () => {
    const layers = Array.from({ length: 9 }, (_, i) =>
      comp(`fc${i}`, 'linear', { inFeatures: 8, outFeatures: 8 }));
    const conns = layers.slice(1).map((l, i) => conn(`fc${i}`, l.id));
    const issues = runAdvisorRules(model([comp('in', 'input', { shape: [8] }), ...layers, comp('out', 'output')],
      [conn('in', 'fc0'), ...conns, conn('fc8', 'out')]));
    const deep = issues.find(i => i.ruleId === 'deep-no-residual');
    expect(deep).toBeTruthy();
    expect(deep?.fix).toBeUndefined();
  });
});

describe('training-recipe rules (R32-R35)', () => {
  it('R32 init-activation-mismatch fires on linear -> sigmoid, not on linear -> relu', () => {
    const bad = runAdvisorRules(model(
      [comp('in', 'input', { shape: [8] }), comp('fc', 'linear', { inFeatures: 8, outFeatures: 8 }), comp('act', 'sigmoid'), comp('out', 'output')],
      [conn('in', 'fc'), conn('fc', 'act'), conn('act', 'out')]));
    const hit = bad.find(i => i.ruleId === 'init-activation-mismatch');
    expect(hit).toBeTruthy();
    expect(hit!.affectedIds).toContain('fc');
    expect(hit!.severity).toBe('info');

    const good = runAdvisorRules(model(
      [comp('in', 'input', { shape: [8] }), comp('fc', 'linear', { inFeatures: 8, outFeatures: 8 }), comp('act', 'relu'), comp('out', 'output')],
      [conn('in', 'fc'), conn('fc', 'act'), conn('act', 'out')]));
    expect(good.some(i => i.ruleId === 'init-activation-mismatch')).toBe(false);
  });

  it('R33 deep-attention-default-init fires at 8 attention layers with the depth-scaled formula', () => {
    const attn = Array.from({ length: 8 }, (_, i) =>
      comp(`attn${i}`, 'multiHeadAttention', { embedDim: 512, numHeads: 8 }));
    const conns = attn.slice(1).map((l, i) => conn(`attn${i}`, l.id));
    const issues = runAdvisorRules(model(
      [comp('in', 'input', { shape: [1, 128] }), ...attn, comp('out', 'output')],
      [conn('in', 'attn0'), ...conns, conn('attn7', 'out')]));
    const hit = issues.find(i => i.ruleId === 'deep-attention-default-init');
    expect(hit).toBeTruthy();
    expect(hit!.affectedIds).toHaveLength(8);
    expect(hit!.suggestion).toMatch(/sqrt/);
  });

  it('R33 stays quiet below the depth threshold', () => {
    const attn = Array.from({ length: 4 }, (_, i) =>
      comp(`attn${i}`, 'multiHeadAttention', { embedDim: 512, numHeads: 8 }));
    const issues = runAdvisorRules(model(
      [comp('in', 'input', { shape: [1, 128] }), ...attn, comp('out', 'output')],
      [conn('in', 'attn0'), conn('attn3', 'out')]));
    expect(issues.some(i => i.ruleId === 'deep-attention-default-init')).toBe(false);
  });

  it('R34 lm-head-vocab-mismatch fires when the output head width differs from vocab', () => {
    const parts = [
      comp('in', 'input', { shape: [1, 128] }),
      comp('emb', 'embedding', { vocabSize: 50257, embedDim: 512 }),
      comp('attn', 'multiHeadAttention', { embedDim: 512, numHeads: 8 }),
      comp('head', 'linear', { inFeatures: 512, outFeatures: 512 }),
      comp('out', 'output'),
    ];
    const wires = [conn('in', 'emb'), conn('emb', 'attn'), conn('attn', 'head'), conn('head', 'out')];
    const issues = runAdvisorRules(model(parts, wires));
    const hit = issues.find(i => i.ruleId === 'lm-head-vocab-mismatch');
    expect(hit).toBeTruthy();
    expect(hit!.affectedIds).toEqual(['head']);

    // matching head -> silent
    const ok = runAdvisorRules(model(
      parts.map(c => c.id === 'head' ? comp('head', 'linear', { inFeatures: 512, outFeatures: 50257 }) : c),
      wires));
    expect(ok.some(i => i.ruleId === 'lm-head-vocab-mismatch')).toBe(false);
  });

  it('R34 stays quiet without attention (plain classifier over an embedding)', () => {
    const issues = runAdvisorRules(model(
      [comp('in', 'input', { shape: [1, 128] }), comp('emb', 'embedding', { vocabSize: 30000, embedDim: 64 }),
       comp('head', 'linear', { inFeatures: 64, outFeatures: 5 }), comp('out', 'output')],
      [conn('in', 'emb'), conn('emb', 'head'), conn('head', 'out')]));
    expect(issues.some(i => i.ruleId === 'lm-head-vocab-mismatch')).toBe(false);
  });

  it('R35 kv-cache-context-budget warns on a KV-heavy full-MHA stack and respects GQA reduction', () => {
    // 40 layers x embedDim 8192 full MHA: 2*8192*2 B/token/layer = 32 KB;
    // 40 layers -> 1.28 MB/token -> ~10.7 GB at 8192 tokens. Over the 4 GB budget.
    const attn = Array.from({ length: 40 }, (_, i) =>
      comp(`attn${i}`, 'multiHeadAttention', { embedDim: 8192, numHeads: 64 }));
    const issues = runAdvisorRules(model(
      [comp('in', 'input', { shape: [1, 128] }), ...attn, comp('out', 'output')],
      [conn('in', 'attn0'), conn('attn39', 'out')]));
    const hit = issues.find(i => i.ruleId === 'kv-cache-context-budget');
    expect(hit).toBeTruthy();
    expect(hit!.severity).toBe('warning');
    expect(hit!.title).toMatch(/GB/);

    // Same stack at 8:1 GQA -> ~1.3 GB, under budget.
    const gqa = Array.from({ length: 40 }, (_, i) =>
      comp(`attn${i}`, 'groupedQueryAttention', { embedDim: 8192, numHeads: 64, numKVHeads: 8 }));
    const ok = runAdvisorRules(model(
      [comp('in', 'input', { shape: [1, 128] }), ...gqa, comp('out', 'output')],
      [conn('in', 'attn0'), conn('attn39', 'out')]));
    expect(ok.some(i => i.ruleId === 'kv-cache-context-budget')).toBe(false);
  });
});

describe('a learned position table summed into the token embedding is positional encoding', () => {
  // GPT-2 / nanoGPT / DocLM: `x = tok_emb(idx) + pos_emb(arange(t))`. The tracer
  // records two `embedding` modules into one `add` (the arange is not a module,
  // so the edge out of the position table is marked inferred), and no
  // positionalEncoding node exists. R10 used to warn on every such model.
  const attnStack = (head: string) => [conn(head, 'ln'), conn('ln', 'attn'), conn('attn', 'out')];
  const tail = [
    comp('ln', 'layerNorm', { normalizedShape: 64 }),
    comp('attn', 'multiHeadAttention', { hiddenDim: 64, numHeads: 4 }),
    comp('out', 'output'),
  ];
  const noPE = (m: ModelArchitecture) => runAdvisorRules(m).some(i => i.ruleId === 'attention-no-pe');

  it('stays quiet on the traced GPT-2 shape (tok_emb + pos_emb into add)', () => {
    const inferred = { ...conn('pos_emb', 'add'), inferred: 'unmodelled-op' } as ComponentConnection;
    expect(noPE(model([
      comp('input', 'input', { shape: [64] }),
      comp('tok_emb', 'embedding', { vocabSize: 32000, embeddingDim: 64 }),
      comp('pos_emb', 'embedding', { vocabSize: 1024, embeddingDim: 64 }),
      comp('add', 'add'),
      ...tail,
    ], [
      conn('input', 'tok_emb'), conn('input', 'pos_emb'), conn('tok_emb', 'add'), inferred,
      ...attnStack('add'),
    ]))).toBe(false);
  });

  it('recognises the table by size when it is not named like one', () => {
    expect(noPE(model([
      comp('input', 'input', { shape: [64] }),
      comp('e_a', 'embedding', { vocabSize: 50257, embeddingDim: 64 }),
      comp('e_b', 'embedding', { vocabSize: 1024, embeddingDim: 64 }),
      comp('add', 'add'),
      ...tail,
    ], [
      conn('input', 'e_a'), conn('input', 'e_b'), conn('e_a', 'add'), conn('e_b', 'add'),
      ...attnStack('add'),
    ]))).toBe(false);
  });

  it('still warns on an attention stack with only a token embedding', () => {
    expect(noPE(model([
      comp('input', 'input', { shape: [64] }),
      comp('tok_emb', 'embedding', { vocabSize: 32000, embeddingDim: 64 }),
      ...tail,
    ], [conn('input', 'tok_emb'), ...attnStack('tok_emb')]))).toBe(true);
  });

  it('still warns when the only table summed in is a two-row segment table', () => {
    expect(noPE(model([
      comp('input', 'input', { shape: [64] }),
      comp('tok_emb', 'embedding', { vocabSize: 30522, embeddingDim: 64 }),
      comp('seg_emb', 'embedding', { vocabSize: 2, embeddingDim: 64 }),
      comp('add', 'add'),
      ...tail,
    ], [
      conn('input', 'tok_emb'), conn('input', 'seg_emb'), conn('tok_emb', 'add'), conn('seg_emb', 'add'),
      ...attnStack('add'),
    ]))).toBe(true);
  });

  it('does not take a lone embedding named pos_emb as evidence when nothing sums it in', () => {
    expect(noPE(model([
      comp('input', 'input', { shape: [64] }),
      comp('pos_emb', 'embedding', { vocabSize: 32000, embeddingDim: 64 }),
      ...tail,
    ], [conn('input', 'pos_emb'), ...attnStack('pos_emb')]))).toBe(true);
  });
});
