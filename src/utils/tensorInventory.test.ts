/** @vitest-environment node */
import { describe, expect, it } from 'vitest';
import type { TensorHeader } from './safetensorsHub';
import { blockSchema, buildTensorInventory, inventoryFacts, splitTensorName } from './tensorInventory';

const t = (shape: number[]): TensorHeader[string] => ({ dtype: 'BF16', shape, data_offsets: [0, 0] });

function llamaLike(layers: number, extra: Record<string, number[]> = {}): TensorHeader {
  const h: TensorHeader = { 'model.embed_tokens.weight': t([32000, 64]), 'model.norm.weight': t([64]), 'lm_head.weight': t([32000, 64]) };
  for (let i = 0; i < layers; i++) {
    for (const g of ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']) {
      h[`model.layers.${i}.${g}.weight`] = t([64, 64]);
    }
    h[`model.layers.${i}.input_layernorm.weight`] = t([64]);
    h[`model.layers.${i}.post_attention_layernorm.weight`] = t([64]);
  }
  for (const [k, shape] of Object.entries(extra)) h[k] = t(shape);
  return h;
}

describe('splitTensorName', () => {
  it('finds the block and the module path under the common family layouts', () => {
    expect(splitTensorName('model.layers.3.self_attn.q_proj.weight')).toEqual({ scope: 'model.layers', block: 3, group: 'self_attn.q_proj' });
    expect(splitTensorName('transformer.h.12.attn.c_attn.bias')).toEqual({ scope: 'transformer.h', block: 12, group: 'attn.c_attn' });
    expect(splitTensorName('bert.encoder.layer.0.attention.self.query.weight')).toEqual({ scope: 'bert.encoder.layer', block: 0, group: 'attention.self.query' });
    expect(splitTensorName('decoder.block.5.layer.0.SelfAttention.q.weight')).toEqual({ scope: 'decoder.block', block: 5, group: 'layer.#.SelfAttention.q' });
  });

  it('inner indices (a Swin stage, an expert) are one group, not one per index', () => {
    expect(splitTensorName('encoder.layers.1.blocks.2.attention.self.key.weight').group).toBe('blocks.#.attention.self.key');
    expect(splitTensorName('encoder.layers.1.blocks.3.attention.self.key.weight').group).toBe('blocks.#.attention.self.key');
    expect(splitTensorName('model.layers.4.mlp.experts.7.w1.weight').group).toBe('mlp.experts.#.w1');
    expect(splitTensorName('decoder.block.5.layer.0.SelfAttention.q.weight').group).toBe('layer.#.SelfAttention.q');
  });

  it('puts un-indexed tensors in the appendix with their whole module path', () => {
    expect(splitTensorName('model.embed_tokens.weight')).toEqual({ scope: null, block: null, group: 'model.embed_tokens' });
    expect(splitTensorName('lm_head.weight')).toEqual({ scope: null, block: null, group: 'lm_head' });
    expect(splitTensorName('conv1.weight')).toEqual({ scope: null, block: null, group: 'conv1' });
  });
});

describe('inventory facts', () => {
  it('counts blocks, tensors and scalars from the header alone', () => {
    const inv = buildTensorInventory(llamaLike(4));
    const f = inventoryFacts(inv);
    expect(f.blockCount).toBe(4);
    expect(f.scopes).toEqual(['model.layers']);
    expect(f.tensorCount).toBe(3 + 4 * 9);
    expect(f.paramCount).toBe(32000 * 64 * 2 + 64 + 4 * (7 * 64 * 64 + 2 * 64));
    expect(f.inconsistentGroups).toEqual([]);
    expect(blockSchema(inv.scopes[0])).toEqual([
      'input_layernorm', 'mlp.down_proj', 'mlp.gate_proj', 'mlp.up_proj', 'post_attention_layernorm',
      'self_attn.k_proj', 'self_attn.o_proj', 'self_attn.q_proj', 'self_attn.v_proj',
    ]);
  });

  it('a tensor injected into one block shows up as a partial group, and stays out of the schema', () => {
    const inv = buildTensorInventory(llamaLike(4, { 'model.layers.0.extra_linear.weight': [64, 64] }));
    const f = inventoryFacts(inv);
    expect(f.blockCount).toBe(4);
    expect(f.inconsistentGroups).toEqual([{ scope: 'model.layers', group: 'extra_linear', presentIn: 1, of: 4 }]);
    expect(blockSchema(inv.scopes[0])).not.toContain('extra_linear');
  });

  it('an added head or a grown vocabulary is appendix, never a block signal', () => {
    const inv = buildTensorInventory(llamaLike(2, { 'score.weight': [5, 64], 'model.embed_tokens.weight': [40000, 64] }));
    const f = inventoryFacts(inv);
    expect(f.inconsistentGroups).toEqual([]);
    expect([...inv.appendix.keys()]).toEqual(['lm_head', 'model.embed_tokens', 'model.norm', 'score']);
  });

  it('an encoder-decoder has two scopes, so one num_hidden_layers is not the number to compare', () => {
    const h: TensorHeader = {};
    for (let i = 0; i < 3; i++) h[`encoder.block.${i}.layer.0.SelfAttention.q.weight`] = t([8, 8]);
    for (let i = 0; i < 2; i++) h[`decoder.block.${i}.layer.0.SelfAttention.q.weight`] = t([8, 8]);
    const f = inventoryFacts(buildTensorInventory(h));
    expect(f.scopes).toEqual(['decoder.block', 'encoder.block']);
    expect(f.blockCount).toBe(5);
  });

  it('a CNN with no indexed blocks reports null, not zero', () => {
    const f = inventoryFacts(buildTensorInventory({ 'conv1.weight': t([64, 3, 7, 7]), 'fc.weight': t([1000, 512]) }));
    expect(f.blockCount).toBeNull();
    expect(f.scopes).toEqual([]);
  });
});
