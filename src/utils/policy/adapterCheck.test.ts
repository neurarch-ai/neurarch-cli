import { describe, expect, it } from 'vitest';
import { adapterLayout, assessAdapter, loraModulePaths, versionBefore } from './adapterCheck';
import { engineIn, refFileKind, scanAdapterConfig, scanModelRefs, scanPins } from './pinCheck';

const SHA = 'a'.repeat(40);
const layers = (prefix: string, n = 3) => Array.from({ length: n }, (_, i) => [`${prefix}layers.${i}.self_attn.q_proj`, `${prefix}layers.${i}.self_attn.v_proj`]).flat();
const lora = (mods: string[]) => mods.flatMap((m) => [`base_model.model.${m}.lora_A.weight`, `base_model.model.${m}.lora_B.weight`]);
const weights = (mods: string[]) => mods.map((m) => `${m}.weight`);
// google/gemma-3-4b-it keeps its language model under language_model (vllm-project/vllm#34186).
const gemma = weights([...layers('language_model.model.'), ...layers('vision_tower.vision_model.encoder.'), 'language_model.model.embed_tokens']);

describe('adapterLayout', () => {
  it('reads target modules out of PEFT tensor names', () => {
    expect(loraModulePaths(['base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight', 'base_model.model.model.layers.0.self_attn.q_proj.lora_B.default.weight', 'base_model.model.x.lora_magnitude_vector', 'unrelated.weight'])).toEqual(['model.layers.0.self_attn.q_proj', 'x']);
  });
  it('flags the adapter the vLLM issue documents as a no-op: trained through a text-only class, so language_model is missing', () => {
    const l = adapterLayout(lora(layers('model.')), gemma)!;
    expect([l.verdict, l.wrapper, l.modules, l.exact]).toEqual(['missing-wrapper', 'language_model', 6, 0]);
  });
  it('accepts the adapter the same issue documents as working: the same segments in the newer order', () => {
    const l = adapterLayout(lora([...layers('model.language_model.'), ...layers('model.vision_tower.vision_model.encoder.')]), gemma)!;
    expect([l.verdict, l.sameLayout, l.modules]).toEqual(['match', 12, 12]);
  });
  it('is exact when the paths are the checkpoint own, and no-match for another architecture', () => {
    expect(adapterLayout(lora(layers('language_model.model.')), gemma)!.verdict).toBe('match');
    expect(adapterLayout(lora(['transformer.h.0.attn.c_attn', 'transformer.h.1.attn.c_attn']), gemma)!.verdict).toBe('no-match');
  });
  it('does not count lm_head against a checkpoint that ties the head and stores none', () => {
    const l = adapterLayout(lora([...layers('language_model.model.'), 'lm_head']), gemma)!;
    expect([l.verdict, l.tiedHead, l.noMatch]).toEqual(['match', 1, 0]);
    expect(adapterLayout(lora(['lm_head']), [...gemma, 'lm_head.weight'])!.verdict).toBe('match');
  });
  it('returns null when there is nothing to compare', () => {
    expect(adapterLayout(['config.weight'], gemma)).toBeNull();
    expect(adapterLayout(lora(layers('model.')), [])).toBeNull();
  });
});

describe('assessAdapter', () => {
  const layout = adapterLayout(lora(layers('model.')), gemma);
  const kinds = (a: Parameters<typeof assessAdapter>[0]) => assessAdapter(a).map((f) => [f.kind, f.severity]);
  it('is high on a vLLM build before the fix, low on one after, and medium when the file does not state the version', () => {
    expect(kinds({ adapter: 'o/a', base: 'google/gemma-3-4b-it', layout, engine: { name: 'vllm', version: '0.32.0' } })).toEqual([['adapter-noop-wrapper', 'high']]);
    expect(kinds({ adapter: 'o/a', base: 'google/gemma-3-4b-it', layout, engine: { name: 'vllm', version: '0.33.0' } })).toEqual([['adapter-wrapper-layout', 'low']]);
    expect(kinds({ adapter: 'o/a', base: 'google/gemma-3-4b-it', layout, engine: { name: 'vllm' } })).toEqual([['adapter-noop-wrapper', 'medium']]);
    expect(kinds({ adapter: 'o/a', base: 'google/gemma-3-4b-it', layout })).toEqual([['adapter-noop-wrapper', 'medium']]);
  });
  it('says nothing about a matching adapter, and names a base that differs from the recorded one or has no commit', () => {
    const ok = adapterLayout(lora(layers('language_model.model.')), gemma);
    expect(assessAdapter({ adapter: 'o/a', base: 'google/gemma-3-4b-it', layout: ok })).toEqual([]);
    expect(kinds({ adapter: 'o/a', base: 'unsloth/gemma-3-4b-it', layout: ok, recordedBase: 'togethercomputer/gemma-3-4b-it', baseCommitRecorded: false })).toEqual([['adapter-base-differs', 'medium'], ['adapter-base-unpinned', 'low']]);
    expect(kinds({ adapter: 'o/a', base: 'Org/M', layout: ok, recordedBase: 'org/m', baseCommitRecorded: true })).toEqual([]);
  });
  it('is high when no target module exists in the base', () => {
    expect(kinds({ adapter: 'o/a', base: 'google/gemma-3-4b-it', layout: adapterLayout(lora(['transformer.h.0.attn.c_attn']), gemma) })).toEqual([['adapter-no-match', 'high']]);
  });
  it('compares versions numerically', () => {
    expect([versionBefore('0.9.2', [0, 33, 0]), versionBefore('v0.32.0', [0, 33, 0]), versionBefore('0.33', [0, 33, 0]), versionBefore('1.0.0', [0, 33, 0]), versionBefore('nightly', [0, 33, 0])]).toEqual([true, true, false, false, undefined]);
  });
});

describe('where adapters and engines are read from', () => {
  it('reads adapters passed to a vLLM or SGLang launch line, with the model they are served on', () => {
    const sh = 'vllm serve org/base --enable-lora --lora-modules a=org/adapter-a b=./local \'{"name": "c", "path": "org/adapter-c"}\' --port 8000\npython -m sglang.launch_server --model-path org/base2 --lora-paths org/adapter-d\n';
    const refs = scanModelRefs('serve.sh', sh).filter((h) => h.adapter);
    expect(refs.map((h) => [h.repo, h.servedBase, h.api, h.line])).toEqual([
      ['org/adapter-a', 'org/base', 'vllm serve --lora-modules', 1],
      ['org/adapter-c', 'org/base', 'vllm serve --lora-modules', 1],
      ['org/adapter-d', 'org/base2', 'python -m sglang.launch_server --lora-paths', 2],
    ]);
    expect(scanPins('serve.sh', sh).some((h) => h.adapter)).toBe(false);
  });
  it('marks the adapter in PeftModel.from_pretrained', () => {
    const py = 'from transformers import AutoModelForCausalLM\nfrom peft import PeftModel\nb = AutoModelForCausalLM.from_pretrained("org/base")\nm = PeftModel.from_pretrained(b, "org/adapter")\n';
    expect(scanModelRefs('load.py', py).map((h) => [h.repo, !!h.adapter])).toEqual([['org/base', false], ['org/adapter', true]]);
  });
  it('reads an exported adapter config: its base, and the commit only when it is one', () => {
    expect(refFileKind('out/peft/adapter_config.json')).toBe('adapter');
    expect(refFileKind('config.json')).toBeNull();
    const cfg = (extra: string) => `{\n  "peft_type": "LORA",\n  "base_model_name_or_path": "org/base"${extra}\n}`;
    expect(scanModelRefs('out/adapter_config.json', cfg('')).map((h) => [h.repo, h.edge, !!h.pinned, h.line, h.syntax])).toEqual([['org/base', 'adapter-base', false, 3, 'json']]);
    expect(scanAdapterConfig(cfg(`,\n  "revision": "${SHA}"`), 'a/adapter_config.json')[0].pinned).toBe(true);
    expect(scanAdapterConfig(cfg(',\n  "revision": "main"'), 'a/adapter_config.json')[0].pinned).toBeUndefined();
    expect(scanAdapterConfig('{"base_model_name_or_path": "/root/checkpoints/x"}', 'a/adapter_config.json')).toEqual([]);
    expect(scanAdapterConfig('not json', 'a/adapter_config.json')).toEqual([]);
  });
  it('reads the engine and its version from an image tag or a pip pin', () => {
    expect(engineIn('FROM vllm/vllm-openai:v0.32.0\nCMD vllm serve x')).toEqual({ name: 'vllm', version: '0.32.0' });
    expect(engineIn('pip install vllm==0.34.0')).toEqual({ name: 'vllm', version: '0.34.0' });
    expect(engineIn('vllm serve org/m')).toEqual({ name: 'vllm' });
    expect(engineIn('image: lmsysorg/sglang:v0.6.1-cu126')).toEqual({ name: 'sglang', version: '0.6.1' });
    expect(engineIn('python train.py')).toBeUndefined();
  });
});

describe('JSON training and serving configs', () => {
  it('reads a Hub model under a config key, with its revision, and leaves model files and tool configs alone', () => {
    expect(refFileKind('configs/guard.json')).toBe('json-config');
    for (const f of ['config.json', 'tokenizer_config.json', 'package.json', 'tsconfig.base.json', 'x.schema.json']) expect(refFileKind(f)).toBeNull();
    const text = JSON.stringify({ train: { model_path: 'meta-llama/Llama-3.1-8B-Instruct', lr: 1e-5 }, judge: { model_id: 'Qwen/Qwen3-8B', revision: 'a'.repeat(40) }, out: './ckpt/run1', api: { model: 'gpt-4o' } }, null, 2);
    const hits = scanModelRefs('configs/guard.json', text);
    expect(hits.map((h) => [h.repo, h.api, h.pinned ?? false, h.via])).toEqual([
      ['meta-llama/Llama-3.1-8B-Instruct', 'model_path:', false, 'config'],
      ['Qwen/Qwen3-8B', 'model_id:', true, 'config'],
    ]);
    expect(hits[0].line).toBe(3);
  });
});

describe('archived serving engines', async () => {
  const { archivedEnginesIn, archivedEngineFinding } = await import('./pinCheck');
  it('names TGI from its launcher or its image, and nothing else', () => {
    expect(archivedEnginesIn('text-generation-launcher --model-id Qwen/Qwen3-8B')).toEqual(['tgi']);
    expect(archivedEnginesIn('image: ghcr.io/huggingface/text-generation-inference:3.3.7')).toEqual(['tgi']);
    expect(archivedEnginesIn('vllm serve Qwen/Qwen3-8B')).toEqual([]);
  });
  it('says so at low severity, with the last release and a way forward', () => {
    expect(archivedEngineFinding('tgi')).toMatchObject({ severity: 'low', message: expect.stringMatching(/archived on GitHub; its last release is v3\.3\.7 \(2025-12-19\)/) });
  });
});

// rsLoRA and DoRA: adapter_config.json's use_rslora / use_dora against the engine that serves it.
// The /incidents case is vllm-project/vllm#10798 (vLLM 0.6.4.post1 served an rsLoRA adapter scaled by alpha / r).
describe('rsLoRA and DoRA on the serving engine', () => {
  const base = { adapter: 'org/adapter', base: 'org/base', layout: null };
  const kinds = (a: Parameters<typeof assessAdapter>[0]) => assessAdapter(a).map((f) => `${f.severity}:${f.kind}`);
  it('vLLM before 0.7.0 ignores use_rslora: high, with the cause named', () => {
    const f = assessAdapter({ ...base, engine: { name: 'vllm', version: '0.6.4' }, rslora: true });
    expect(f).toMatchObject([{ severity: 'high', kind: 'adapter-rslora', url: 'https://github.com/vllm-project/vllm/pull/6909' }]);
    expect(f[0].message).toMatch(/lora_alpha \/ sqrt\(r\).*lora_alpha \/ r.*vLLM 0\.6\.4 ignores use_rslora/);
  });
  it('vLLM 0.7.0 and later applies it; with no version stated it is a medium that says so', () => {
    expect(kinds({ ...base, engine: { name: 'vllm', version: '0.7.0' }, rslora: true })).toEqual([]);
    expect(kinds({ ...base, engine: { name: 'vllm' }, rslora: true })).toEqual(['medium:adapter-rslora']);
  });
  it('SGLang scales every adapter by alpha / r, and neither engine loads DoRA', () => {
    expect(kinds({ ...base, engine: { name: 'sglang', version: '0.5.22' }, rslora: true })).toEqual(['high:adapter-rslora']);
    expect(kinds({ ...base, engine: { name: 'vllm', version: '0.32.0' }, dora: true })).toEqual(['high:adapter-dora']);
    expect(kinds({ ...base, engine: { name: 'sglang' }, dora: true })).toEqual(['high:adapter-dora']);
  });
  it('loaded through PEFT (no serving engine), both apply and nothing is said', () => {
    expect(kinds({ ...base, rslora: true, dora: true })).toEqual([]);
  });
});
