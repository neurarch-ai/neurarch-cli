/** @vitest-environment node */
import { describe, expect, it } from 'vitest';
import { checkComfyWorkflow } from './comfyWorkflow';

/** API format ("Save (API)"): an SDXL checkpoint sampling a 16-channel SD3 latent. */
const sdxlOnSd3Latent = {
  '4': { class_type: 'CheckpointLoaderSimple', inputs: { ckpt_name: 'sd_xl_base_1.0.safetensors' }, _meta: { title: 'Load Checkpoint' } },
  '5': { class_type: 'EmptySD3LatentImage', inputs: { width: 1024, height: 1024, batch_size: 1 } },
  '6': { class_type: 'CLIPTextEncode', inputs: { text: 'a cat', clip: ['4', 1] } },
  '7': { class_type: 'CLIPTextEncode', inputs: { text: '', clip: ['4', 1] } },
  '3': {
    class_type: 'KSampler',
    inputs: { seed: 1, steps: 20, cfg: 7, sampler_name: 'euler', scheduler: 'normal', denoise: 1,
      model: ['4', 0], positive: ['6', 0], negative: ['7', 0], latent_image: ['5', 0] },
    _meta: { title: 'KSampler' },
  },
  '8': { class_type: 'VAEDecode', inputs: { samples: ['3', 0], vae: ['4', 2] } },
};

/**
 * UI format ("Save"): Flux dev through UNETLoader and a LoRA, sampling an
 * EmptySD3LatentImage, which is what the official Flux workflow uses.
 * Links are [id, fromNode, fromSlot, toNode, toSlot, type].
 */
const fluxOnFluxLatent = {
  nodes: [
    { id: 12, type: 'UNETLoader', inputs: [], outputs: [{ name: 'MODEL', type: 'MODEL', links: [1] }], widgets_values: ['flux1-dev.safetensors', 'default'] },
    { id: 20, type: 'LoraLoaderModelOnly', inputs: [{ name: 'model', type: 'MODEL', link: 1 }], outputs: [{ name: 'MODEL', type: 'MODEL', links: [2] }], widgets_values: ['style.safetensors', 1] },
    { id: 27, type: 'EmptySD3LatentImage', inputs: [], outputs: [{ name: 'LATENT', type: 'LATENT', links: [3] }], widgets_values: [1024, 1024, 1] },
    { id: 30, type: 'Reroute', inputs: [{ name: '', type: '*', link: 3 }], outputs: [{ name: '', type: 'LATENT', links: [4] }] },
    { id: 31, type: 'KSampler', title: 'Flux sampler',
      inputs: [
        { name: 'model', type: 'MODEL', link: 2 },
        { name: 'positive', type: 'CONDITIONING', link: null },
        { name: 'negative', type: 'CONDITIONING', link: null },
        { name: 'latent_image', type: 'LATENT', link: 4 },
      ],
      outputs: [{ name: 'LATENT', type: 'LATENT', links: [] }], widgets_values: [1, 'fixed', 20, 1, 'euler', 'simple', 1] },
  ],
  links: [
    [1, 12, 0, 20, 0, 'MODEL'],
    [2, 20, 0, 31, 0, 'MODEL'],
    [3, 27, 0, 30, 0, 'LATENT'],
    [4, 30, 0, 31, 3, 'LATENT'],
  ],
};

describe('checkComfyWorkflow', () => {
  it('flags an SDXL checkpoint fed an SD3 latent, naming both nodes and both counts', () => {
    const r = checkComfyWorkflow(sdxlOnSd3Latent);
    expect(r.format).toBe('api');
    expect(r.checked).toBe(1);
    expect(r.findings).toHaveLength(1);
    const f = r.findings[0];
    expect(f.nodeId).toBe('3');
    expect(f.title).toMatch(/16-channel latent fed to a model that expects 4/);
    expect(f.detail).toMatch(/sd_xl_base_1\.0\.safetensors \(SDXL/);
    expect(f.detail).toMatch(/EmptySD3LatentImage/);
    expect(f.detail).toMatch(/node 4/);
    expect(f.detail).toMatch(/node 5/);
  });

  it('passes Flux fed a Flux latent, through a LoRA and a reroute, in the UI format', () => {
    const r = checkComfyWorkflow(fluxOnFluxLatent);
    expect(r.format).toBe('ui');
    expect(r.checked).toBe(1);
    expect(r.skipped).toBe(0);
    expect(r.findings).toEqual([]);
  });

  it('follows a hires-fix chain through a latent upscale and a first sampler', () => {
    const wf = {
      ...sdxlOnSd3Latent,
      '5': { class_type: 'EmptyLatentImage', inputs: { width: 1024, height: 1024, batch_size: 1 } },
      '9': { class_type: 'LatentUpscaleBy', inputs: { samples: ['3', 0], upscale_method: 'nearest-exact', scale_by: 1.5 } },
      '10': { class_type: 'KSampler', inputs: { model: ['11', 0], latent_image: ['9', 0], positive: ['6', 0], negative: ['7', 0] } },
      '11': { class_type: 'CheckpointLoaderSimple', inputs: { ckpt_name: 'sd3.5_large.safetensors' } },
    };
    const r = checkComfyWorkflow(wf);
    expect(r.checked).toBe(2);
    expect(r.findings.map(f => f.nodeId)).toEqual(['10']);
    expect(r.findings[0].title).toMatch(/4-channel latent fed to a model that expects 16/);
  });

  it('skips, never guesses, a model or latent node it does not know', () => {
    const wf = {
      ...sdxlOnSd3Latent,
      '4': { class_type: 'CheckpointLoaderSimple', inputs: { ckpt_name: 'my_model.safetensors' } },
    };
    expect(checkComfyWorkflow(wf)).toMatchObject({ checked: 0, skipped: 1, findings: [] });
    const wf2 = { ...sdxlOnSd3Latent, '5': { class_type: 'SomeCustomLatentNode', inputs: {} } };
    expect(checkComfyWorkflow(wf2)).toMatchObject({ checked: 0, skipped: 1, findings: [] });
  });

  it('never throws on something that is not a workflow', () => {
    for (const x of [null, 42, 'x', [], {}, { nodes: 'no' }, { a: { class_type: 7 } }]) {
      expect(checkComfyWorkflow(x).findings).toEqual([]);
    }
    expect(checkComfyWorkflow({}).format).toBeNull();
  });
});
