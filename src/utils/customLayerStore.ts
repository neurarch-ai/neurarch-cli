const STORAGE_KEY = 'neurarch-custom-layers';

export interface CustomLayerParam {
  name: string;
  type: 'int' | 'float' | 'str' | 'bool';
  default: any;
}

export interface CustomLayerDef {
  id: string;
  name: string;
  icon: string;
  code: string;
  params: CustomLayerParam[];
  createdAt: number;
}

function load(): CustomLayerDef[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch { return []; }
}

function save(layers: CustomLayerDef[]): void {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(layers)); } catch { /* ignore */ }
}

export function getCustomLayers(): CustomLayerDef[] { return load(); }

export function saveCustomLayer(def: Omit<CustomLayerDef, 'id' | 'createdAt'>): CustomLayerDef {
  const layers = load();
  const newDef: CustomLayerDef = { ...def, id: `cl-${Date.now()}`, createdAt: Date.now() };
  save([...layers, newDef]);
  window.dispatchEvent(new Event('neurarch:custom-layers-updated'));
  return newDef;
}

export function deleteCustomLayer(id: string): void {
  save(load().filter(l => l.id !== id));
  window.dispatchEvent(new Event('neurarch:custom-layers-updated'));
}

export function getCustomLayerById(id: string): CustomLayerDef | undefined {
  return load().find(l => l.id === id);
}

/** Parse __init__ params from a PyTorch nn.Module code string */
export function parseCustomLayerParams(code: string): CustomLayerParam[] {
  const match = code.match(/def __init__\(self,([^)]*)\)/);
  if (!match) return [];
  const paramStr = match[1];
  const params: CustomLayerParam[] = [];
  for (const token of paramStr.split(',')) {
    const part = token.trim();
    if (!part || part === 'self' || part === '*args' || part === '**kwargs') continue;
    const [nameRaw, defaultRaw] = part.split('=').map(s => s.trim());
    const name = nameRaw.replace(/:.*/, '').trim();
    if (!name) continue;
    let type: CustomLayerParam['type'] = 'int';
    let def: any = 0;
    if (defaultRaw !== undefined) {
      if (defaultRaw === 'True' || defaultRaw === 'False') {
        type = 'bool'; def = defaultRaw === 'True';
      } else if (defaultRaw.startsWith('"') || defaultRaw.startsWith("'")) {
        type = 'str'; def = defaultRaw.replace(/['"]/g, '');
      } else if (defaultRaw.includes('.')) {
        type = 'float'; def = parseFloat(defaultRaw);
      } else {
        type = 'int'; def = parseInt(defaultRaw) || 0;
      }
    }
    params.push({ name, type, default: def });
  }
  return params;
}
