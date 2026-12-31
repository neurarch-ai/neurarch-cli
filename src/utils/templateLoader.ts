/**
 * Template loader — loads templates from public/templates/
 */

import { ModelArchitecture, MLComponent, ComponentConnection } from '@/types';
import { toast } from '@/utils/toastStore';
import { rebuildNodeIO } from './graphIO';

export interface TemplateInfo {
  key: string;
  name: string;
  description: string;
  /** When to pick this template — 1–2 sentences of selection guidance. */
  whenToUse?: string;
  icon: string;
  category: string;
  folder: string;
  popular?: boolean;
  isNew?: boolean;
}

export interface LoadedTemplate {
  info: TemplateInfo;
  model: ModelArchitecture;
  code?: string;
}

const generateId = () => `comp-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`;
const generateConnId = () => `conn-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`;

/**
 * Wire up template components (models loaded from file need connections).
 *
 * Exported because the static architecture pages (scripts/architecture-pages.ts)
 * read the same model.json without going through this loader: four templates
 * ship with an empty `connections` array and are chained here, so a second
 * definition of "what a template's graph is" would have shown those four as a
 * pile of disconnected nodes on a public page while the app drew a chain.
 */
export function connectComponents(components: MLComponent[]): ComponentConnection[] {
  const connections: ComponentConnection[] = [];
  
  for (let i = 0; i < components.length - 1; i++) {
    const from = components[i];
    const to = components[i + 1];
    
    connections.push({
      id: generateConnId(),
      from: from.id,
      to: to.id,
      fromPort: 'bottom',
      toPort: 'top',
    });
  }
  
  return connections;
}

/**
 * Load template list
 */
export async function loadTemplateList(): Promise<TemplateInfo[]> {
  try {
    const response = await fetch('/templates/templates.json');
    if (!response.ok) {
      toast.warn('Could not load templates, check your connection');
      return [];
    }
    const data = await response.json();
    return data.templates || [];
  } catch {
    toast.warn('Could not load templates, check your connection');
    return [];
  }
}

/**
 * Load model data for a single template.
 * If the JSON already contains connections[], use them directly.
 * Otherwise fall back to sequential auto-connect.
 */
export async function loadTemplateModel(folder: string): Promise<ModelArchitecture | null> {
  try {
    const response = await fetch(`/templates/${folder}/model.json`);
    if (!response.ok) {
      console.error(`Failed to load template model from ${folder}`);
      return null;
    }
    const modelData = await response.json();

    // Remap component IDs to fresh unique IDs
    const idMap: Record<string, string> = {};
    const newComponents = modelData.components.map((comp: any, idx: number) => {
      const newId = generateId();
      idMap[comp.id || `old-${idx}`] = newId;
      return {
        ...comp,
        id: newId,
        inputs: [],
        outputs: [],
      };
    });

    let updatedConnections: ComponentConnection[];

    // Prefer explicit connections from JSON (supports non-linear topologies)
    if (Array.isArray(modelData.connections) && modelData.connections.length > 0) {
      updatedConnections = modelData.connections.map((conn: any) => ({
        id:       generateConnId(),
        from:     idMap[conn.from] ?? conn.from,
        to:       idMap[conn.to]   ?? conn.to,
        fromPort: (conn.fromPort as ComponentConnection['fromPort']) ?? 'bottom',
        toPort:   (conn.toPort   as ComponentConnection['toPort'])   ?? 'top',
      }));
      // Rebuild inputs/outputs arrays from connections (the source of truth)
      rebuildNodeIO(newComponents, updatedConnections);
    } else {
      // Fallback: sequential auto-connect
      const connections = connectComponents(newComponents);
      updatedConnections = connections.map(conn => ({
        ...conn,
        from: idMap[conn.from] || conn.from,
        to:   idMap[conn.to]   || conn.to,
      }));
      rebuildNodeIO(newComponents, updatedConnections);
    }

    return {
      ...modelData,
      components: newComponents,
      connections: updatedConnections,
    };
  } catch (error) {
    console.error(`Error loading template model from ${folder}:`, error);
    return null;
  }
}

/**
 * Load a template by its key (e.g. "llama3-block") for agent compare-to-reference.
 * Returns the raw ModelArchitecture with positions/params intact (no canvas placement).
 */
export async function loadTemplateById(templateId: string): Promise<ModelArchitecture | null> {
  const list = await loadTemplateList();
  const info = list.find(t => t.key === templateId || t.folder === templateId);
  if (!info) return null;
  return loadTemplateModel(info.folder);
}

/**
 * Load code for a single template
 */
export async function loadTemplateCode(folder: string): Promise<string | null> {
  try {
    const response = await fetch(`/templates/${folder}/code.py`);
    if (!response.ok) {
      // Code file is optional
      return null;
    }
    const contentType = response.headers.get('content-type');
    // Check if HTML was returned (possible 404 redirect to index.html)
    if (contentType && contentType.includes('text/html')) {
      console.warn(`Template code file ${folder}/code.py returned HTML, skipping`);
      return null;
    }
    const text = await response.text();
    // Check if content is HTML (typically starts with <!doctype html>)
    if (text.trim().toLowerCase().startsWith('<!doctype') || text.trim().toLowerCase().startsWith('<html')) {
      console.warn(`Template code file ${folder}/code.py contains HTML, skipping`);
      return null;
    }
    return text;
  } catch (error) {
    console.error(`Error loading template code from ${folder}:`, error);
    return null;
  }
}

/**
 * Load full template (model + code)
 */
export async function loadTemplate(folder: string): Promise<LoadedTemplate | null> {
  const list = await loadTemplateList();
  const info = list.find(t => t.folder === folder);
  
  if (!info) {
    console.error(`Template folder ${folder} not found in templates.json`);
    return null;
  }
  
  const model = await loadTemplateModel(folder);
  if (!model) {
    return null;
  }
  
  const code = await loadTemplateCode(folder);
  
  return {
    info,
    model,
    code: code || undefined,
  };
}

/**
 * Group templates by category
 */
export function groupTemplatesByCategory(templates: TemplateInfo[]): Record<string, TemplateInfo[]> {
  const grouped: Record<string, TemplateInfo[]> = {};
  
  templates.forEach(template => {
    if (!grouped[template.category]) {
      grouped[template.category] = [];
    }
    grouped[template.category].push(template);
  });
  
  return grouped;
}

