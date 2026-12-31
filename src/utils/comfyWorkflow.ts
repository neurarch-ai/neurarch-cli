/**
 * comfyWorkflow: the one ComfyUI mistake a graph read can catch for certain.
 *
 * A sampler denoises a latent with a model, and the two have to agree on how
 * many channels a latent has: SD1.5 and SDXL work in 4, SD3 and Flux in 16. Feed
 * a 16-channel EmptySD3LatentImage to an SDXL checkpoint (or a 36-channel
 * patch-embed a 32-channel latent) and the run dies at the first conv with a
 * shape error that names neither node. Four of the architecture "no" answers in
 * the forum read behind the plan extensions were exactly this.
 *
 * `checkComfyWorkflow` reads both formats ComfyUI saves:
 *   - the UI format (`{ nodes: [...], links: [...] }`, what "Save" writes), and
 *   - the API format (`{ "3": { class_type, inputs }, ... }`, what "Save (API)"
 *     writes and what the HTTP API takes),
 * finds every sampler, walks its `latent_image` input back to the node that made
 * the latent and its `model` input back to the loader, and flags a sampler whose
 * two sides name different channel counts.
 *
 * The tables below are small and explicit on purpose. A node not in them is
 * skipped, never guessed: a false "mismatch" on a working Flux workflow would
 * teach people to ignore the check, which is worse than not having it.
 * Channel counts are read from ComfyUI's own source (comfy/latent_formats.py and
 * the node definitions cited per row), as of the 2025 tree.
 */

export interface ComfyFinding {
  /** The sampler whose two inputs disagree. */
  nodeId: string;
  title: string;
  detail: string;
}

export interface ComfyCheck {
  /** Which of the two save formats was read; null when it was neither. */
  format: 'ui' | 'api' | null;
  /** Samplers whose model and latent were both resolved to a channel count. */
  checked: number;
  /** Samplers skipped because one side ran into a node the tables do not know. */
  skipped: number;
  findings: ComfyFinding[];
}

/**
 * Nodes that MAKE a latent, and how many channels it has.
 *  - EmptyLatentImage: nodes.py, `torch.zeros([batch_size, 4, height // 8, width // 8])`.
 *  - EmptySD3LatentImage: comfy_extras/nodes_sd3.py, 16 channels (SD3 and Flux latents).
 *  - EmptyHunyuanLatentVideo: comfy_extras/nodes_hunyuan.py, 16 channels (also used by Wan 2.1 workflows).
 *  - EmptyMochiLatentVideo: comfy_extras/nodes_mochi.py, 12 channels.
 *  - EmptyLTXVLatentVideo: comfy_extras/nodes_lt.py, 128 channels.
 *  - EmptyCosmosLatentVideo: comfy_extras/nodes_cosmos.py, 16 channels.
 *  - WanImageToVideo: comfy_extras/nodes_wan.py, latent output (slot 2) 16 channels.
 * Keyed by class name; `slot` restricts the count to one output where a node has several.
 */
const LATENT_PRODUCERS: Record<string, { channels: number; slot?: number }> = {
  EmptyLatentImage: { channels: 4 },
  EmptySD3LatentImage: { channels: 16 },
  EmptyHunyuanLatentVideo: { channels: 16 },
  EmptyMochiLatentVideo: { channels: 12 },
  EmptyLTXVLatentVideo: { channels: 128 },
  EmptyCosmosLatentVideo: { channels: 16 },
  WanImageToVideo: { channels: 16, slot: 2 },
};

/**
 * Nodes that pass a latent through with its channel count unchanged, and the
 * input the latent comes in on. A sampler is one of these too: its output is
 * the input latent denoised (the hires-fix chain KSampler -> LatentUpscale ->
 * KSampler depends on it).
 */
const LATENT_PASSTHROUGH: Record<string, string> = {
  LatentUpscale: 'samples',
  LatentUpscaleBy: 'samples',
  SetLatentNoiseMask: 'samples',
  RepeatLatentBatch: 'samples',
  LatentFromBatch: 'samples',
  LatentFlip: 'samples',
  LatentRotate: 'samples',
  LatentCrop: 'samples',
  KSampler: 'latent_image',
  KSamplerAdvanced: 'latent_image',
  SamplerCustom: 'latent_image',
  SamplerCustomAdvanced: 'latent_image',
};

/** The samplers, i.e. the nodes where a model meets a latent. */
const SAMPLERS = new Set(['KSampler', 'KSamplerAdvanced', 'SamplerCustom', 'SamplerCustomAdvanced']);

/** Loaders, and which widget names the weights file. Output slot 0 is MODEL, slot 2 (checkpoints) is VAE. */
const MODEL_LOADERS: Record<string, string> = {
  CheckpointLoaderSimple: 'ckpt_name',
  UNETLoader: 'unet_name',
};

/**
 * Model families a weights file name identifies, and their latent channels
 * (comfy/latent_formats.py: SD15 and SDXL `latent_channels = 4`; SD3 and Flux
 * `latent_channels = 16`). Anything else is unknown and the sampler is skipped:
 * a file called `my_model.safetensors` says nothing about its latent space.
 */
const FAMILIES: Array<{ family: string; channels: number; re: RegExp }> = [
  { family: 'SD3', channels: 16, re: /sd3|stable[-_ ]?diffusion[-_ ]?3/i },
  { family: 'Flux', channels: 16, re: /flux/i },
  { family: 'SDXL', channels: 4, re: /sdxl|sd_xl|xl[-_]base|xl[-_]refiner|pony/i },
  { family: 'SD1.5', channels: 4, re: /sd[-_ ]?1[-_.]?5|v1[-_]5|sd15/i },
];

/** A class name that states its own channel count ("...16ch...", "...4Channel..."). */
const CLASS_CHANNELS = /(\d+)[-_ ]?ch(?:annel)?s?(?![a-z])/i;

interface Node {
  id: string;
  classType: string;
  title: string;
  /** Linked inputs: name -> [source node id, source output slot]. */
  links: Map<string, [string, number]>;
  /** Widget values by input name (API format), or by position (UI format). */
  widgets: Map<string, unknown>;
  widgetList: unknown[];
}

function str(v: unknown): string | null {
  return typeof v === 'string' ? v : typeof v === 'number' ? String(v) : null;
}

/** Normalise either save format into one node map, or null when it is neither. */
function readWorkflow(json: unknown): { format: 'ui' | 'api'; nodes: Map<string, Node> } | null {
  if (!json || typeof json !== 'object' || Array.isArray(json)) return null;
  const o = json as Record<string, unknown>;
  const nodes = new Map<string, Node>();

  if (Array.isArray(o.nodes)) {
    // UI format. Links are [id, fromNode, fromSlot, toNode, toSlot, type] in
    // the classic save, objects with origin_id / origin_slot in the newer one.
    const linkSrc = new Map<string, [string, number]>();
    for (const l of Array.isArray(o.links) ? o.links : []) {
      if (Array.isArray(l) && l.length >= 3) {
        const id = str(l[0]); const from = str(l[1]);
        if (id && from) linkSrc.set(id, [from, Number(l[2]) || 0]);
      } else if (l && typeof l === 'object') {
        const r = l as Record<string, unknown>;
        const id = str(r.id); const from = str(r.origin_id);
        if (id && from) linkSrc.set(id, [from, Number(r.origin_slot) || 0]);
      }
    }
    for (const raw of o.nodes) {
      if (!raw || typeof raw !== 'object') continue;
      const n = raw as Record<string, unknown>;
      const id = str(n.id);
      const classType = str(n.type);
      if (!id || !classType) continue;
      const links = new Map<string, [string, number]>();
      for (const inp of Array.isArray(n.inputs) ? n.inputs : []) {
        if (!inp || typeof inp !== 'object') continue;
        const i = inp as Record<string, unknown>;
        const name = str(i.name); const link = str(i.link);
        const src = link ? linkSrc.get(link) : undefined;
        if (name != null && src) links.set(name, src);
      }
      const widgetList = Array.isArray(n.widgets_values) ? n.widgets_values : [];
      nodes.set(id, { id, classType, title: str(n.title) ?? classType, links, widgets: new Map(), widgetList });
    }
    return { format: 'ui', nodes };
  }

  // API format: every value an object with class_type.
  const entries = Object.entries(o).filter(([, v]) => v && typeof v === 'object' && typeof (v as Record<string, unknown>).class_type === 'string');
  if (!entries.length) return null;
  for (const [id, v] of entries) {
    const n = v as Record<string, unknown>;
    const classType = n.class_type as string;
    const links = new Map<string, [string, number]>();
    const widgets = new Map<string, unknown>();
    const inputs = n.inputs && typeof n.inputs === 'object' ? (n.inputs as Record<string, unknown>) : {};
    for (const [name, val] of Object.entries(inputs)) {
      if (Array.isArray(val) && val.length === 2 && str(val[0]) != null && typeof val[1] === 'number') links.set(name, [str(val[0])!, val[1]]);
      else widgets.set(name, val);
    }
    const meta = n._meta && typeof n._meta === 'object' ? (n._meta as Record<string, unknown>) : {};
    nodes.set(id, { id, classType, title: str(meta.title) ?? classType, links, widgets, widgetList: [] });
  }
  return { format: 'api', nodes };
}

/** The weights file a loader names: by widget name (API), or the first widget (UI, where it is always first). */
function weightsName(n: Node): string | null {
  const key = MODEL_LOADERS[n.classType];
  if (!key) return null;
  return str(n.widgets.get(key)) ?? str(n.widgetList[0]);
}

function familyOf(file: string | null): { family: string; channels: number } | null {
  if (!file) return null;
  const hit = FAMILIES.find(f => f.re.test(file));
  return hit ? { family: hit.family, channels: hit.channels } : null;
}

interface Resolved { node: Node; channels: number; why: string }

/** Walk a latent back to the node that made it. Null at the first node the tables do not know. */
function latentSource(nodes: Map<string, Node>, start: [string, number] | undefined): Resolved | null {
  let cur = start;
  for (let hops = 0; cur && hops < 64; hops++) {
    const n = nodes.get(cur[0]);
    if (!n) return null;
    if (n.classType === 'Reroute') { cur = [...n.links.values()][0]; continue; } // a UI wire bend, nothing else
    const prod = LATENT_PRODUCERS[n.classType];
    if (prod && (prod.slot == null || prod.slot === cur[1])) return { node: n, channels: prod.channels, why: `${n.classType} makes ${prod.channels}-channel latents` };
    const named = CLASS_CHANNELS.exec(n.classType);
    if (named) return { node: n, channels: Number(named[1]), why: `${n.classType} names ${named[1]} channels` };
    const through = LATENT_PASSTHROUGH[n.classType];
    if (!through) return null;
    cur = n.links.get(through);
  }
  return null;
}

/**
 * Walk a sampler's model back to its loader. A node with a `model` input is a
 * model patch (LoRA loaders, ModelSampling*, FreeU, guiders): ComfyUI's model
 * patchers change weights or sampling, never the latent format, so following
 * `model` (and a SamplerCustomAdvanced's `guider`) is safe. The walk stops, and
 * the sampler is skipped, at anything that is neither.
 */
function modelSource(nodes: Map<string, Node>, sampler: Node): Resolved | null {
  let cur = sampler.links.get('model') ?? sampler.links.get('guider');
  for (let hops = 0; cur && hops < 64; hops++) {
    const n = nodes.get(cur[0]);
    if (!n) return null;
    if (n.classType === 'Reroute') { cur = [...n.links.values()][0]; continue; }
    if (MODEL_LOADERS[n.classType]) {
      const file = weightsName(n);
      const fam = familyOf(file);
      return fam ? { node: n, channels: fam.channels, why: `${n.classType} loads ${file} (${fam.family}, ${fam.channels}-channel latents)` } : null;
    }
    const named = CLASS_CHANNELS.exec(n.classType);
    if (named) return { node: n, channels: Number(named[1]), why: `${n.classType} names ${named[1]} channels` };
    cur = n.links.get('model');
  }
  return null;
}

/**
 * Read a ComfyUI workflow and flag every sampler whose model and latent
 * disagree on channel count. Never throws; an unreadable payload comes back
 * with `format: null` and no findings.
 */
export function checkComfyWorkflow(json: unknown): ComfyCheck {
  const wf = readWorkflow(json);
  if (!wf) return { format: null, checked: 0, skipped: 0, findings: [] };
  const findings: ComfyFinding[] = [];
  let checked = 0;
  let skipped = 0;
  for (const n of wf.nodes.values()) {
    if (!SAMPLERS.has(n.classType)) continue;
    const latent = latentSource(wf.nodes, n.links.get('latent_image'));
    const model = modelSource(wf.nodes, n);
    if (!latent || !model) { skipped++; continue; }
    checked++;
    if (latent.channels !== model.channels) {
      findings.push({
        nodeId: n.id,
        title: `${n.title}: a ${latent.channels}-channel latent fed to a model that expects ${model.channels}`,
        detail: `model: ${model.why} (node ${model.node.id}); latent_image: ${latent.why} (node ${latent.node.id}). `
          + `The first conv of the model will refuse the tensor. Use a latent node made for this model family.`,
      });
    }
  }
  return { format: wf.format, checked, skipped, findings };
}
