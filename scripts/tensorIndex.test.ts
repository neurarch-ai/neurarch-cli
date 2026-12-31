import { describe, it, expect } from 'vitest';
import { weightLineage, lineageSentence, alignNames, indexRowOf, tensorKind, type TensorIndexRow } from './tensorIndex';

const row = (t: TensorIndexRow['t']): TensorIndexRow => ({ repo: 'x', sha: 's', at: 'a', t });
const layers = (n: number, h = 'h', prefix = 'model.') => Object.fromEntries(Array.from({ length: n }, (_, i) => [`${prefix}layers.${i}.mlp.down_proj.weight`, [h, 100] as [string, number]]));

describe('weightLineage', () => {
  it('byte-identical re-upload (unsloth/Llama-3.2-1B-Instruct vs Meta)', () => {
    const w = weightLineage(row(layers(146)), row(layers(146)));
    expect(w.verdict).toBe('identical');
    expect(lineageSentence('meta-llama/Llama-3.2-1B-Instruct', w)).toMatch(/byte-identical .* all 146 tensors/);
  });
  it('head-only (ViT pets: classifier changed, backbone identical)', () => {
    const base = row({ ...layers(198), 'classifier.weight': ['a', 768000], 'classifier.bias': ['b', 1000] });
    const der = row({ ...layers(198), 'classifier.weight': ['c', 28416], 'classifier.bias': ['d', 37] });
    expect(weightLineage(base, der).verdict).toBe('head-only');
  });
  it('sparse edit (MIT: 2 of 488 tensors)', () => {
    const der = layers(488); der['model.layers.15.mlp.down_proj.weight'] = ['x', 100]; der['model.layers.19.mlp.down_proj.weight'] = ['y', 100];
    const w = weightLineage(row(layers(488)), row(der));
    expect(w).toMatchObject({ verdict: 'sparse', changed: 2, common: 488 });
    expect(w.examples).toEqual(['model.layers.15.mlp.down_proj.weight', 'model.layers.19.mlp.down_proj.weight']);
  });
  it('full: says how much differs, never names the method (an abliteration of 106 of 775 tensors lands here too)', () => {
    const w = weightLineage(row(layers(290)), row(layers(290, 'z')));
    expect(w.verdict).toBe('full');
    const der = layers(775); for (let i = 0; i < 106; i++) der[`model.layers.${i}.mlp.down_proj.weight`] = ['o', 100];
    const s = lineageSentence('ornith-ai/Ornith-1.5-9B', weightLineage(row(layers(775)), row(der)));
    expect(s).toMatch(/^Differs from ornith-ai\/Ornith-1.5-9B in 106 of 775 aligned tensors .*the other 669 are byte-identical\.$/);
    expect(s).not.toMatch(/fine-tune/);
  });
  it('aligns names across a dropped prefix instead of calling them unrelated (Qwen3-Embedding vs Qwen3-0.6B-Base)', () => {
    const al = alignNames(Object.keys(layers(10)), Object.keys(layers(10, 'h', '')));
    expect(al.common).toHaveLength(10);
    expect(weightLineage(row(layers(10)), row(layers(10, 'h', ''))).verdict).toBe('identical');
  });
  it('a model that drops a large share of the base is a different structure, not a fine-tune (whisper turbo)', () => {
    const base = layers(1259); const der = Object.fromEntries(Object.entries(layers(587, 'z')));
    const w = weightLineage(row(base), row(der));
    expect(w.verdict).toBe('different-structure');
    expect(lineageSentence('openai/whisper-large-v3', w)).toMatch(/587 align .* 672 of the base's are gone/);
  });

  // Shapes copied from the phase 2 index (2026-11-05).
  const dense = (n: number, dt: string, h = 'h') => {
    const t: TensorIndexRow['t'] = {};
    for (let i = 0; i < n; i++) {
      t[`model.layers.${i}.mlp.down_proj.weight`] = [`${h}w${i}`, 100, dt];
      t[`model.layers.${i}.input_layernorm.weight`] = [`${h}n${i}`, 10, dt];
    }
    return t;
  };
  it('FP8 with scale tensors: the quantized layers are counted apart, the rest are compared (Qwen3-8B-FP8)', () => {
    const base = dense(36, 'BF16');
    const der = dense(36, 'BF16');
    for (let i = 0; i < 36; i++) {
      der[`model.layers.${i}.mlp.down_proj.weight`] = [`q${i}`, 100, 'F8_E4M3'];
      der[`model.layers.${i}.mlp.down_proj.weight_scale_inv`] = [`s${i}`, 1, 'BF16'];
    }
    const w = weightLineage(row(base), row(der));
    expect(w.verdict).toBe('requantized');
    expect(w.requant).toEqual({ direction: 'quantized', layers: 36, kept: 36, keptChanged: 0, keptRecast: 0, keptChangedKinds: {} });
    expect(lineageSentence('Qwen/Qwen3-8B', w)).toBe('A quantization of Qwen/Qwen3-8B: 36 layers re-encoded; of the 36 tensors left unquantized, 36 byte-identical to the base.');
  });
  it('AWQ that stores the unquantized tensors in F16: a cast, never reported as an edit (Qwen2.5-7B-Instruct-AWQ)', () => {
    const base = dense(28, 'BF16');
    const der: TensorIndexRow['t'] = {};
    for (let i = 0; i < 28; i++) {
      der[`model.layers.${i}.mlp.down_proj.qweight`] = [`q${i}`, 10, 'I32'];
      der[`model.layers.${i}.mlp.down_proj.qzeros`] = [`z${i}`, 1, 'I32'];
      der[`model.layers.${i}.mlp.down_proj.scales`] = [`s${i}`, 1, 'F16'];
      der[`model.layers.${i}.input_layernorm.weight`] = [`f${i}`, 10, 'F16'];
    }
    const w = weightLineage(row(base), row(der));
    expect(w.requant).toMatchObject({ kept: 28, keptChanged: 28, keptRecast: 28 });
    expect(w.casts).toEqual(['BF16>F16']);
    const s = lineageSentence('Qwen/Qwen2.5-7B-Instruct', w);
    expect(s).toContain('28 cast to another dtype (BF16 to F16), so their hashes cannot compare values');
    expect(s).not.toMatch(/edit|changed at the same dtype/);
  });
  it('a packed weight with no scale tensor of its own is still re-encoded, not a cast (dtype rule)', () => {
    const base = dense(4, 'BF16');
    const der = dense(4, 'BF16');
    der['model.layers.0.mlp.down_proj.weight_scale'] = ['s', 1, 'F32'];
    for (let i = 0; i < 4; i++) der[`model.layers.${i}.mlp.down_proj.weight`] = [`p${i}`, 50, 'U8'];
    const w = weightLineage(row(base), row(der));
    expect(w.requant).toMatchObject({ layers: 4, kept: 4, keptChanged: 0 });
  });
  it('dequantized from MXFP4 blocks (unsloth/gpt-oss-20b-BF16)', () => {
    const base = dense(24, 'BF16');
    const der = dense(24, 'BF16');
    for (let i = 0; i < 24; i++) {
      delete base[`model.layers.${i}.mlp.down_proj.weight`];
      base[`model.layers.${i}.mlp.experts.down_proj_blocks`] = [`b${i}`, 10, 'U8'];
      base[`model.layers.${i}.mlp.experts.down_proj_scales`] = [`c${i}`, 1, 'U8'];
      delete der[`model.layers.${i}.mlp.down_proj.weight`];
      der[`model.layers.${i}.mlp.experts.down_proj`] = [`d${i}`, 100, 'BF16'];
    }
    const w = weightLineage(row(base), row(der));
    expect(w.requant).toMatchObject({ direction: 'dequantized', layers: 24, kept: 24, keptChanged: 0 });
    expect(lineageSentence('openai/gpt-oss-20b', w)).toMatch(/^A dequantization of openai\/gpt-oss-20b: 24 layers re-encoded/);
  });
  it('every changed tensor also changed dtype: recast, not a fine-tune (Whisper-Hindi2Hinglish-Prime)', () => {
    const w = weightLineage(row(dense(10, 'F16')), row(dense(10, 'F32', 'z')));
    expect(w.verdict).toBe('recast');
    expect(lineageSentence('openai/whisper-large-v3', w)).toMatch(/also stored in another dtype \(F16 to F32\): 20 of 20\. A cast changes every byte/);
  });
  it('aligns an MLX export whose text model and head carry different prefixes than the base', () => {
    const base = ['model.language_model.layers.0.mlp.weight', 'model.language_model.embed_tokens.weight', 'lm_head.weight'];
    const der = ['language_model.model.layers.0.mlp.weight', 'language_model.model.embed_tokens.weight', 'language_model.lm_head.weight'];
    expect(alignNames(base, der).common).toHaveLength(3);
  });
  it('FP8 base to NVFP4: a conversion between encodings (nvidia/MiniMax-M2.5-NVFP4)', () => {
    const base = dense(8, 'BF16'); const der = dense(8, 'BF16');
    for (let i = 0; i < 8; i++) {
      base[`model.layers.${i}.mlp.down_proj.weight`] = [`f${i}`, 100, 'F8_E4M3'];
      base[`model.layers.${i}.mlp.down_proj.weight_scale_inv`] = [`i${i}`, 1, 'F32'];
      der[`model.layers.${i}.mlp.down_proj.weight`] = [`u${i}`, 50, 'U8'];
      der[`model.layers.${i}.mlp.down_proj.weight_scale`] = [`s${i}`, 1, 'F8_E4M3'];
      der[`model.layers.${i}.mlp.down_proj.weight_scale_2`] = [`t${i}`, 1, 'F32'];
    }
    const w = weightLineage(row(base), row(der));
    expect(w.requant).toMatchObject({ direction: 'converted', layers: 8, kept: 8, keptChanged: 0 });
    expect(lineageSentence('MiniMaxAI/MiniMax-M2.5', w)).toMatch(/^A conversion of MiniMaxAI\/MiniMax-M2.5 from one quantized encoding to another: 8 layers re-encoded; of the 8 tensors left unquantized, 8 byte-identical/);
  });
  it('the same quantized encoding on both sides is not a conversion (a fine-tune of an FP8 model)', () => {
    const fp8 = (h: string) => {
      const t = dense(8, 'BF16');
      for (let i = 0; i < 8; i++) { t[`model.layers.${i}.mlp.down_proj.weight`] = [`${h}${i}`, 100, 'F8_E4M3']; t[`model.layers.${i}.mlp.down_proj.weight_scale_inv`] = [`${h}s${i}`, 1, 'F32']; }
      return t;
    };
    const w = weightLineage(row(fp8('a')), row(fp8('b')));
    expect(w.verdict).not.toBe('requantized');
    expect(w.requant).toBeUndefined();
  });
  it('bitsandbytes 4-bit is a quantization, not a different structure (unsloth/mistral-7b-v0.3-bnb-4bit)', () => {
    const base = dense(4, 'BF16'); const der = dense(4, 'BF16');
    for (let i = 0; i < 4; i++) {
      const w = `model.layers.${i}.mlp.down_proj.weight`;
      der[w] = [`u${i}`, 50, 'U8'];
      for (const sfx of ['absmax', 'nested_absmax', 'quant_map', 'nested_quant_map', 'quant_state.bitsandbytes__nf4']) der[`${w}.${sfx}`] = [`${sfx}${i}`, 1, sfx.startsWith('quant_state') ? 'U8' : 'F32'];
    }
    const w = weightLineage(row(base), row(der));
    expect(w.verdict).toBe('requantized');
    expect(w.requant).toMatchObject({ direction: 'quantized', layers: 4, kept: 4, keptChanged: 0 });
  });
  it('a repo that ships consolidated.safetensors next to HF shards is indexed once, from the HF shards (Mistral-7B-v0.3)', () => {
    const r = indexRowOf({ repo: 'mistralai/Mistral-7B-v0.3', sha: 's', tensors: {
      'layers.0.attention.wq.weight': ['BF16', [4, 4], 'aa', 'consolidated.safetensors'],
      'model.layers.0.self_attn.q_proj.weight': ['BF16', [4, 4], 'aa', 'model-00001-of-00003.safetensors'],
    } }, 'at');
    expect(Object.keys(r.t)).toEqual(['model.layers.0.self_attn.q_proj.weight']);
    const only = indexRowOf({ repo: 'x', sha: 's', tensors: { 'w': ['BF16', [2], 'bb', 'consolidated.safetensors'] } }, 'at');
    expect(Object.keys(only.t)).toEqual(['w']); // the only file is kept
  });
  it('says which kinds of unquantized tensors changed, by name, never why (AWQ norms, Qwen3-8B-AWQ)', () => {
    const base = dense(4, 'BF16'); const der = dense(4, 'BF16');
    for (let i = 0; i < 4; i++) {
      der[`model.layers.${i}.mlp.down_proj.qweight`] = [`q${i}`, 10, 'I32'];
      der[`model.layers.${i}.mlp.down_proj.scales`] = [`s${i}`, 1, 'BF16'];
      delete der[`model.layers.${i}.mlp.down_proj.weight`];
      der[`model.layers.${i}.input_layernorm.weight`] = [`folded${i}`, 10, 'BF16'];
    }
    const w = weightLineage(row(base), row(der));
    expect(w.requant).toMatchObject({ keptChanged: 4, keptRecast: 0, keptChangedKinds: { norm: 4 } });
    expect(lineageSentence('Qwen/Qwen3-8B', w)).toContain('4 changed at the same dtype (all norm weights)');
  });
  it('names tensor kinds from the name alone', () => {
    expect(['model.norm.weight', 'model.embed_tokens.weight', 'lm_head.weight', 'model.layers.0.mlp.gate.weight', 'model.layers.0.mlp.gate.e_score_correction_bias', 'model.layers.0.self_attn.q_proj.bias', 'model.layers.0.self_attn.q_proj.weight'].map(tensorKind))
      .toEqual(['norm', 'embedding', 'head', 'router', 'router', 'bias', 'other']);
  });
});

