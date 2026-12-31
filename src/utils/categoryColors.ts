// Single source of truth for category accent colors.
//
// Neurarch's brand is a single-hue violet system (one purple ramp anchored on
// --v-500 / #7c5cff). Category colors are therefore NOT a free rainbow: they are
// a curated walk within the cool violet band (indigo ~232 deg to magenta
// ~300 deg). Every value harmonizes with the primary violet, separated by a
// controlled hue + lightness step rather than by jumping across the whole wheel,
// so the canvas and palette read as one system instead of flat-UI confetti.
// Categories that land close in hue stay distinguishable via their Glyph icon
// (see CATEGORY_GLYPH in components/icons/Glyph.tsx).
//
// The opt-in "color by type" mode (useProviderStore.colorByTypeEnabled) uses a
// separate high-contrast semantic palette (colorRole in XFlowCanvas) for users
// who want maximum role separation. That is a deliberate power feature and lives
// outside this brand ramp on purpose.

// Light-theme contrast: all values below were checked to meet WCAG 3:1 for UI /
// graphical elements against a white surface (verified range 3.29–4.35), so the
// palette swatches, icons and dots stay legible in light mode. Node-header TEXT
// is separately safe because the node softens the fill and flips to dark- or
// light-text based on its luminance (soften + isLightHex in XFlowCanvas).
//
// Layer categories (the 12 in componentRegistry ComponentDefinition.category),
// ordered as a hue walk from indigo to magenta so adjacent categories differ.
export const LAYER_CATEGORY_COLOR: Record<string, string> = {
  graph:         '#5c74ff', // indigo
  cv:            '#6167ff', // indigo-blue
  tabular:       '#6d63ff', // periwinkle
  basic:         '#7c5cff', // primary violet (the anchor)
  normalization: '#8a72db', // muted violet
  nlp:           '#8f5cff', // blue-violet
  multimodal:    '#9d5cff', // violet
  llm:           '#a855f7', // purple
  rl:            '#b45cf2', // purple-magenta
  audio:         '#c05cec', // magenta
  activation:    '#cf5cdd', // orchid
  utility:       '#9088b5', // violet-grey (neutral utility)
};

// Block categories (BlockCategory in utils/blockLibrary), mapped into the same
// violet family so a block's accent matches the layer family it belongs to.
export const BLOCK_CATEGORY_COLOR: Record<string, string> = {
  general:     '#7c5cff',
  cv:          '#6167ff',
  transformer: '#a855f7',
  sequence:    '#8f5cff',
  compound:    '#c05cec',
  graph:       '#5c74ff',
  generative:  '#cf5cdd',
  rl:          '#b45cf2',
  multimodal:  '#9d5cff',
};

// Brand fallback whenever a category is missing/unknown.
export const CATEGORY_FALLBACK = '#7c5cff';

/** Accent color for a layer category, always violet-family. */
export function colorForCategory(category?: string): string {
  return (category && LAYER_CATEGORY_COLOR[category]) || CATEGORY_FALLBACK;
}
