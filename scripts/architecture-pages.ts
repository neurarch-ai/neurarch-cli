/**
 * architecture-pages — one indexable page per shipped template, built from the
 * graph itself.
 *
 * The 36 templates were invisible: `gallery.html` lists papers and HuggingFace
 * families, the templates had no URL at all, and nothing in `public/` said what
 * is inside one. This turns each `public/templates/<folder>/model.json` into
 * a static page whose content is derived, never written by hand: the layer
 * table with propagated shapes, the estimated parameter count, the verifier's
 * verdict on that exact graph, and the PyTorch the exporter emits for it.
 *
 * Two properties are the point:
 *
 * 1. **The content cannot go stale.** Every number comes from the same
 *    functions the app runs. `architecture-pages.test.ts` rebuilds and diffs
 *    against what is committed, so a registry change that moves a shape or a
 *    param count fails CI until the pages are rebuilt.
 * 2. **The gallery cannot contain a design our own verifier blocks.** A
 *    template with a blocking finding is skipped and reported, rather than
 *    published under a page that says the verifier catches these.
 *
 * Every page has a markdown twin and a row in `/a/index.json`, because half the
 * readers are agents: an agent can list the architectures, fetch the graph JSON
 * behind any of them, edit it, and POST it to `/api/v1/check`.
 *
 * Build with `npm run build:arch-pages`.
 */
import fs from 'node:fs';
import path from 'node:path';
import type { ModelArchitecture, MLComponent, TensorShape } from '../src/types';
import { componentRegistry } from '../src/components/MLComponents/componentRegistry';
import { propagateShapes } from '../src/utils/shapeInference';
import { estimateLayerParams, fmtParams } from '../src/utils/paramEstimator';
import { lintModelGraph, verdictFor, type EngineFinding } from '../src/utils/lintGraph';
import { ADVISOR_RULE_IDS } from '../src/utils/architectureAdvisor';
import { GUARDRAIL_GATE_IDS } from '../src/utils/agentGuardrails';
import { buildPlan } from '../src/utils/modelPlan';
import { generatePyTorchCode } from '../src/utils/codeGenerator';
import { connectComponents } from '../src/utils/templateLoader';
import { rebuildNodeIO } from '../src/utils/graphIO';

export { SITE, OG_IMAGE, OG_IMAGE_ALT, OG_IMAGE_META } from './siteMeta';
import { SITE, OG_IMAGE_META } from './siteMeta';

/** Same origin as SITE; kept as its own name because API URLs and page URLs
 *  were once on different hosts and callers still read it by this name. */
export const API_BASE = 'https://www.neurarch.com';

/** The checks that read ONE graph, derived rather than typed. It was written out
 *  by hand in two places here and went stale the moment a rule was added. The
 *  catalogue's headline is larger: its edit checks compare a change with its
 *  base, and a page about one graph has no base to compare with. */
export const STRUCTURAL_CHECKS = ADVISOR_RULE_IDS.length + GUARDRAIL_GATE_IDS.length;

/** Where the architecture comes from.
 *
 * These pages compete for the same attention as the awesome-* lists, and every
 * entry on one of those is "paper + year + code". We had the layer table, the
 * propagated shapes, the parameter count and a runnable export, and no way to
 * say WHICH paper the graph is, which is the one field a curator needs before
 * they will link to it.
 *
 * `arxiv` is present only where the id was verified; a wrong id is a citation
 * that 404s, which is worse than a title. `null` for the whole field is
 * deliberate and means "this graph is a shape, not a paper".
 */
export interface PaperRef {
  title: string;
  authors: string;
  year: number;
  arxiv?: string;
  venue?: string;
}

export interface TemplateInfo {
  key: string;
  name: string;
  description: string;
  whenToUse: string;
  icon: string;
  category: string;
  folder: string;
  paper?: PaperRef | null;
  popular?: boolean;
  isNew?: boolean;
}

export interface ArchitectureFacts {
  info: TemplateInfo;
  model: ModelArchitecture;
  layers: LayerRow[];
  layerCount: number;
  params: number;
  paramsHuman: string;
  inputShape: TensorShape | null;
  outputShape: TensorShape | null;
  verdict: 'pass' | 'warn' | 'fail';
  findings: EngineFinding[];
  code: string;
}

export interface LayerRow {
  index: number;
  name: string;
  type: string;
  typeLabel: string;
  params: string;
  outShape: string;
}

export interface BuildResult {
  /** Path relative to `public/`, mapped to the file's full text. */
  files: Record<string, string>;
  facts: ArchitectureFacts[];
  /** Templates held back from the gallery, with the reason a reader would want. */
  skipped: { key: string; name: string; reason: string }[];
}

// ── Graph loading ────────────────────────────────────────────────────────────

/** The graph as the app has it after loading, which is not quite what is on
 *  disk: four templates ship with an empty `connections` array and are chained
 *  in array order by the loader, and two ship without the `inputs`/`outputs`
 *  cache the exporter walks. Both steps come from the loader itself, so a page
 *  can never describe a different graph than the canvas draws. */
function normalize(raw: ModelArchitecture): ModelArchitecture {
  const components = raw.components.map((c) => ({ ...c }));
  const connections = raw.connections?.length ? raw.connections : connectComponents(components);
  rebuildNodeIO(components, connections);
  return { ...raw, components, connections };
}

// ── Formatting ───────────────────────────────────────────────────────────────

const esc = (s: string): string =>
  String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c] as string));

const fmtShape = (s: TensorShape | null | undefined): string =>
  Array.isArray(s) && s.length > 0 ? s.join(' × ') : '';

/** The params worth showing in a table row: the ones that set the size of the
 *  layer, in a fixed order so two rows of the same type read the same way. */
const SHOWN_PARAMS = [
  'shape', 'outFeatures', 'inFeatures', 'outChannels', 'inChannels', 'kernelSize', 'stride',
  'padding', 'embedDim', 'numHeads', 'numKVHeads', 'hiddenSize', 'numLayers', 'ffDim',
  'intermediateSize', 'numExperts', 'topK', 'patchSize', 'vocabSize', 'maxLen', 'p',
  'normalizedShape', 'depthMultiplier', 'numClasses',
];

function paramText(comp: MLComponent): string {
  const p = comp.params ?? {};
  const parts: string[] = [];
  for (const k of SHOWN_PARAMS) {
    if (p[k] === undefined || p[k] === null || p[k] === '') continue;
    const v = Array.isArray(p[k]) ? `[${(p[k] as unknown[]).join(', ')}]` : String(p[k]);
    parts.push(`${k}=${v}`);
    if (parts.length === 3) break;
  }
  return parts.join(', ');
}

const paperUrl = (p: PaperRef): string | null =>
  p.arxiv ? `https://arxiv.org/abs/${p.arxiv}` : null;

const paperCite = (p: PaperRef): string =>
  `${p.authors} (${p.year}). ${p.title}${p.venue ? `. ${p.venue}` : ''}`;

const typeLabel = (type: string): string =>
  componentRegistry[type as keyof typeof componentRegistry]?.name ?? type;

// ── Facts ────────────────────────────────────────────────────────────────────

export function factsFor(info: TemplateInfo, raw: ModelArchitecture): ArchitectureFacts {
  const model = normalize(raw);
  const prop = propagateShapes(model);
  let params = 0;
  const layers: LayerRow[] = model.components.map((c, i) => {
    const shapes = prop.shapes.get(c.id);
    params += estimateLayerParams(c.type, c.params, shapes?.in ?? []);
    return {
      index: i + 1,
      name: c.name,
      type: c.type,
      typeLabel: typeLabel(c.type),
      params: paramText(c),
      outShape: fmtShape(shapes?.out),
    };
  });
  const findings = lintModelGraph(model);
  const first = model.components.find((c) => c.type === 'input');
  const last = [...model.components].reverse().find((c) => c.type === 'output')
    ?? model.components[model.components.length - 1];
  return {
    info,
    model,
    layers,
    layerCount: model.components.length,
    params,
    paramsHuman: params > 0 ? fmtParams(params) : 'n/a',
    inputShape: first ? prop.shapes.get(first.id)?.out ?? null : null,
    outputShape: last ? prop.shapes.get(last.id)?.out ?? null : null,
    verdict: verdictFor(findings).verdict,
    findings,
    code: generatePyTorchCode(model),
  };
}

// ── The page ─────────────────────────────────────────────────────────────────

const STYLES = `/* Generated by scripts/architecture-pages.ts — edit the generator, not this file. */
:root {
  --b1: #4f46e5; --b2: #9333ea;
  --ink: #0d1b2e; --muted: #4a6480; --soft: #6a829e;
  --line: #e6e9f2; --bg: #f7f8fc; --card: #ffffff;
  --grad: linear-gradient(135deg, var(--b1), var(--b2));
  --ok: #0f7b53; --warn: #9a6300;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 15px/1.65 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; -webkit-font-smoothing: antialiased; }
a { color: var(--b1); text-decoration: none; }
a:hover { text-decoration: underline; }
header { position: sticky; top: 0; z-index: 10; display: flex; align-items: center; gap: 12px; padding: 12px 24px; background: rgba(255,255,255,0.85); backdrop-filter: blur(8px); border-bottom: 1px solid var(--line); }
.brand { display: inline-flex; align-items: center; gap: 8px; font-weight: 800; font-size: 16px; color: var(--ink); }
.brand:hover { text-decoration: none; }
.brand .mark { width: 24px; height: 24px; border-radius: 6px; background: var(--grad); color: #fff; display: inline-flex; align-items: center; justify-content: center; font-weight: 800; font-size: 14px; }
header .spacer { flex: 1; }
header .nav { font-weight: 600; font-size: 13px; color: var(--muted); }
.open-app { background: var(--grad); color: #fff; font-weight: 600; font-size: 13px; padding: 7px 14px; border-radius: 8px; }
.open-app:hover { text-decoration: none; opacity: 0.94; }
main { max-width: 940px; margin: 0 auto; padding: 34px 24px 80px; }
.crumb { font-size: 13px; color: var(--soft); margin: 0 0 12px; }
h1 { font-size: 33px; letter-spacing: -0.02em; margin: 0 0 8px; }
.lead { font-size: 17px; color: var(--muted); margin: 0 0 22px; max-width: 730px; }
h2 { font-size: 19px; letter-spacing: -0.01em; margin: 36px 0 6px; }
.sub { color: var(--soft); font-size: 13.5px; margin: 0 0 14px; }
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 10px; margin: 0 0 8px; }
.stat { border: 1px solid var(--line); border-radius: 11px; background: var(--card); padding: 11px 14px; }
.stat .k { font-size: 11px; font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase; color: var(--soft); }
.stat .v { font-size: 19px; font-weight: 700; letter-spacing: -0.01em; margin-top: 2px; }
.stat .v.ok { color: var(--ok); }
.stat .v.warn { color: var(--warn); }
.card { border: 1px solid var(--line); border-radius: 12px; background: var(--card); padding: 16px 18px; }
.table-wrap { overflow-x: auto; border: 1px solid var(--line); border-radius: 12px; background: var(--card); }
table { border-collapse: collapse; width: 100%; font-size: 13.5px; }
th, td { text-align: left; padding: 8px 14px; border-bottom: 1px solid var(--line); white-space: nowrap; }
th { font-size: 11px; letter-spacing: 0.04em; text-transform: uppercase; color: var(--soft); font-weight: 700; }
tr:last-child td { border-bottom: none; }
td.n { color: var(--soft); width: 34px; }
td.mono, .shape { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px; }
.finding { display: flex; gap: 10px; padding: 9px 0; border-bottom: 1px solid var(--line); align-items: baseline; }
.finding:last-child { border-bottom: none; }
.sev { font-size: 10.5px; font-weight: 800; letter-spacing: 0.04em; text-transform: uppercase; border-radius: 999px; padding: 2px 8px; }
.sev.warn { color: var(--warn); background: color-mix(in srgb, #d08700 13%, transparent); }
.sev.info { color: var(--muted); background: color-mix(in srgb, #64748b 12%, transparent); }
.rule { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: var(--soft); }
pre { margin: 0; padding: 15px 18px; overflow-x: auto; background: #0f1424; color: #dbe3f4; border-radius: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px; line-height: 1.6; }
.cta { display: flex; flex-wrap: wrap; gap: 10px; margin: 22px 0 0; align-items: center; }
.cta .open-app { font-size: 14px; padding: 9px 18px; }
.chips { display: flex; flex-wrap: wrap; gap: 7px; }
.chip { display: inline-block; border: 1px solid var(--line); background: var(--card); border-radius: 999px; padding: 4px 11px; font-size: 12.5px; font-weight: 600; color: var(--muted); }
a.chip:hover { border-color: color-mix(in srgb, var(--b1) 35%, var(--line)); color: var(--b1); text-decoration: none; }
/* Severity chips, for the check pages (public/r/*). Without these three the
   severity on every rule page renders as a neutral grey chip, which is the one
   piece of information on the page a reader is actually there for: whether this
   stops a run or is advice. Same three names the engine and the API return, so
   the page reads the same as the verdict it describes. */
.chip.sev-block { border-color: rgba(190,24,60,.28); background: rgba(190,24,60,.07); color: #9f1239; }
.chip.sev-warn  { border-color: rgba(154,99,0,.28);  background: rgba(154,99,0,.08);  color: var(--warn); }
.chip.sev-info  { border-color: rgba(15,123,83,.24); background: rgba(15,123,83,.07); color: var(--ok); }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 11px; }
a.card:hover { border-color: color-mix(in srgb, var(--b1) 30%, var(--line)); text-decoration: none; box-shadow: 0 6px 16px rgba(79,70,229,0.09); }
.c-title { font-weight: 700; font-size: 14px; color: var(--ink); }
.c-sub { font-size: 12.5px; color: var(--soft); margin-top: 3px; }
.c-meta { font-size: 12px; color: var(--soft); margin-top: 6px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
footer { border-top: 1px solid var(--line); padding: 28px 24px; text-align: center; color: var(--soft); font-size: 13px; }
footer a { margin: 0 8px; }
/* ── The phone ──────────────────────────────────────────────────────────────
   These pages are read on a phone at least as often as at a desk: a /diff/ or
   /m/ link arrives in a chat and the reader is not sitting anywhere. This block
   is the whole mobile treatment for five page families (/a/, /m/, /diff/, /d/,
   /r/), because they all load this one file. Verify with: npm run audit:mobile

   The header is the only row that cannot wrap: at 390px the four nav links
   pushed the Open-the-app button past the right edge and gave the whole page a
   26px horizontal scroll. Brand and the button are what a phone needs. */
@media (max-width: 640px) { header .nav { display: none; } }
@media (max-width: 600px) {
  h1 { font-size: 26px; }
  main { padding: 24px 16px 60px; }
  .lead { font-size: 16px; }
  header { padding: 10px 16px; }
  footer { padding: 24px 16px; }
  /* Text columns wrap here and buy back a column's worth of width; the ones
     that only mean anything as a single token (a shape, a parameter count, a
     row number) stay on one line and scroll. */
  th, td { padding: 7px 10px; white-space: normal; }
  td.n, .shape { white-space: nowrap; }
  /* A table that scrolls gives no sign that it does: the reader sees a clipped
     column and reads it as the whole table. These four layers are the standard
     scroll-shadow: the two content-anchored gradients ride with the content and cover
     the shadow at whichever end has nothing more to show, so a shadow appears
     exactly on the side there is more to read. */
  .table-wrap {
    background:
      linear-gradient(to right, var(--card) 30%, rgba(255,255,255,0)) 0 0 / 26px 100% no-repeat local,
      linear-gradient(to left, var(--card) 30%, rgba(255,255,255,0)) 100% 0 / 26px 100% no-repeat local,
      radial-gradient(farthest-side at 0 50%, rgba(13,27,46,.14), rgba(13,27,46,0)) 0 0 / 11px 100% no-repeat scroll,
      radial-gradient(farthest-side at 100% 50%, rgba(13,27,46,.14), rgba(13,27,46,0)) 100% 0 / 11px 100% no-repeat scroll,
      var(--card);
    -webkit-overflow-scrolling: touch;
  }
  /* The exported PyTorch keeps its indentation and scrolls; wrapping Python at
     390px would mean re-indenting it, and the point of the block is that it is
     the file. */
  pre { padding: 13px 15px; font-size: 12px; }
  .stats { grid-template-columns: repeat(auto-fit, minmax(46%, 1fr)); }
  .grid { grid-template-columns: minmax(0, 1fr); }
  .cta .open-app { width: 100%; text-align: center; padding: 12px 18px; }
}
`;

/** One shared analytics module rather than an inline copy per page.
 *
 * The pages are the whole point of this surface, and they shipped with no
 * instrumentation at all: there was no way to know whether anyone arrives, or
 * whether arriving turns into opening the canvas. Two channels, deliberately
 * independent:
 *
 * 1. `/api/metrics/visit`, which is server-side, geo-tagged and works TODAY.
 *    landing.html fires the same row, but only from inside PostHog's `loaded`
 *    callback, so with the project key still a placeholder it never fires at
 *    all. Here it does not depend on PostHog, only on Do-Not-Track.
 * 2. PostHog, when a key is configured, using the same placeholder contract as
 *    landing.html so one substitution turns on every static page at once.
 *
 * The conversion itself (page → graph on the canvas) is recorded app-side by
 * `track('template_loaded', { source: 'architecture_page' })`, which dual-writes
 * to usage_events and is therefore countable without PostHog either.
 */
const ANALYTICS_JS = `/* Generated by scripts/architecture-pages.ts \u2014 edit the generator, not this file. */
(function () {
  var KEY = 'POSTHOG_PROJECT_KEY';
  var configured = KEY !== 'POSTHOG_PROJECT_' + 'KEY';
  var dnt = navigator.doNotTrack === '1' || window.doNotTrack === '1' || navigator.msDoNotTrack === '1';
  // An automated browser (our recorders, any Playwright check) is not a visitor.
  if (dnt || navigator.webdriver === true) return;

  var path = location.pathname;

  // The channel that sent them. Every link a tool prints carries a
  // utm_source query param; a direct visit has none and sends null.
  var source = null;
  try { source = new URLSearchParams(location.search).get('utm_source'); } catch (e) { /* older browser, no attribution */ }

  // Every surface named here has to exist in KNOWN_SURFACES in
  // api/metrics/[action].ts, or the row falls back to 'landing' and inflates
  // the one count nothing else can correct. 'calibration' was in this list
  // and not in that one for as long as both have existed.
  var surface = path.indexOf('/gallery') === 0 ? 'gallery'
    : path.indexOf('/calibration') === 0 ? 'calibration'
    : path.indexOf('/rules') === 0 ? 'reference'
    : path.indexOf('/compare') === 0 ? 'compare'
    : 'architecture';
  var page = (path.split('/').pop() || 'index').replace(/\\.html$/, '') || 'index';

  // The app's anonymous id (getAnonId in src/lib/posthog.ts), shared on purpose:
  // same origin, same key, so someone who reads a page and then opens the canvas
  // is ONE visitor in both tables instead of an IP hash sitting next to an
  // unrelated anon_id. That is what makes page \u2192 graph a conversion rather
  // than a ratio between two identity spaces.
  var ANON_KEY = 'mf-anon-id';
  var visitorId = null;
  try {
    visitorId = localStorage.getItem(ANON_KEY);
    if (!visitorId) {
      visitorId = (window.crypto && crypto.randomUUID) ? crypto.randomUUID() : String(Date.now()) + Math.random().toString(36).slice(2);
      localStorage.setItem(ANON_KEY, visitorId);
    }
  } catch (e) { /* private mode: the visit still counts, it just cannot be linked */ }

  try {
    fetch('/api/metrics/visit', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      keepalive: true,
      body: JSON.stringify({ surface: surface, path: path, referer: document.referrer || null, visitor_id: visitorId, source: source }),
    }).catch(function () {});
  } catch (e) { /* never break the page for a metric */ }

  if (!configured) return;
  var s = document.createElement('script');
  s.src = 'https://us-assets.i.posthog.com/static/array.js';
  s.async = true;
  s.crossOrigin = 'anonymous';
  s.onload = function () {
    if (!window.posthog) return;
    window.posthog.init(KEY, {
      api_host: 'https://us.i.posthog.com',
      autocapture: false,
      capture_pageview: false,
      persistence: 'localStorage+cookie',
      respect_dnt: true,
      loaded: function (ph) {
        ph.register({ app: 'neurarch', surface: surface, env: location.hostname.indexOf('vercel') >= 0 ? 'preview' : 'production' });
        ph.capture('$pageview', { page: page, surface: surface });
      },
    });
  };
  document.head.appendChild(s);

  document.addEventListener('click', function (e) {
    var t = e.target && e.target.closest ? e.target.closest('a') : null;
    if (!t || !window.posthog) return;
    var href = t.getAttribute('href') || '';
    if (href.indexOf('template=') >= 0) {
      window.posthog.capture('cta_click', { label: 'open_on_canvas', architecture: page, href: href });
    }
  });
})();
`;

/**
 * The top bar every generated page carries, copied from the homepage
 * (public/landing.html) so a visitor who lands on one of the long-tail pages
 * (/a/, /m/, /r/, /d/, /changes/, /changes-feeds/) sees the same site they
 * would from the front door. One constant, so the page sets cannot drift
 * apart again: they had three different navs before this. On a phone the
 * links hide (arch.css) and the brand plus the app button stay.
 */
/**
 * The top bar of every generated page (/a, /m, /r, /d, /changes, /changes-feeds,
 * /diff, /providers and the calibration pages). Same links, same order, as the
 * homepage's own bar (src/components/HomePage/HomePage.tsx, `.hp-links`), which
 * page-crosslinks.test.ts checks. Until 2026-11-25 it copied the retired
 * /landing page's bar (Try it, See it, Bot) and its button said "Open app".
 */
export const SITE_NAV = `  <header>
    <a class="brand" href="/"><span class="mark">N</span> Neurarch</a>
    <span class="spacer"></span>
    <a class="nav" href="/#hp-how">How it works</a>
    <a class="nav" href="/why-now">Why now</a>
    <a class="nav" href="/changes/">Changes feed</a>
    <a class="nav" href="/#hp-pricing">Pricing</a>
    <a class="nav" href="/docs.html">Docs</a>
    <a class="open-app" href="/#try">Pre-check a model</a>
  </header>
`;

export const head = (title: string, description: string, canonical: string, extra = ''): string => `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <link rel="icon" type="image/svg+xml" href="/icon-n.svg?v=2" />
  <link rel="apple-touch-icon" href="/apple-touch-icon.png" />
  <link rel="manifest" href="/manifest.webmanifest" />
  <title>${esc(title)}</title>
  <meta name="description" content="${esc(description)}" />
  <link rel="canonical" href="${canonical}" />
  <meta property="og:type" content="article" />
  <meta property="og:title" content="${esc(title)}" />
  <meta property="og:description" content="${esc(description)}" />
  <meta property="og:url" content="${canonical}" />
  ${OG_IMAGE_META}
  <meta name="twitter:card" content="summary_large_image" />
  <link rel="stylesheet" href="/a/arch.css" />
  <script src="/a/analytics.js" defer></script>
${extra}</head>
<body>
${SITE_NAV}`;

export const FOOT = `
  <footer>
    <a href="/a/">All architectures</a>
    <a href="/m/">Real checkpoints</a>
    <a href="/providers/">Providers</a>
    <a href="/d/">Datasets</a>
    <a href="/rules.html">The checks</a>
    <a href="/docs.html">Docs</a>
    <a href="/">Home</a>
    <span>&copy; Neurarch</span>
  </footer>
</body>
</html>
`;

/** The footer for the release-gate surfaces (/changes/, /changes-feeds/,
 *  /providers/, /why-now). The architecture, dataset and design-rule pages
 *  are research and the older design app's, so they sit under a labelled
 *  group instead of beside the gate's own pages. */
export const GATE_FOOT = `
  <footer>
    <a href="/changes/">Model changes</a>
    <a href="/changes-feeds/">Change feeds</a>
    <a href="/m/">Real checkpoints</a>
    <a href="/providers/">Providers</a>
    <a href="/docs">Docs</a>
    <a href="/">Home</a>
    <span>&copy; Neurarch</span>
    <br />
    <span>Research and the older design app:</span>
    <a href="/a/">Architectures</a>
    <a href="/d/">Datasets</a>
    <a href="/rules.html">Design rules</a>
  </footer>
</body>
</html>
`;

/** How many lines of the exported file to show. Enough to see the real module
 *  and its layer list, short enough that the page is still about the design. */
const CODE_LINES = 46;

function codeExcerpt(code: string): { text: string; truncated: boolean } {
  const lines = code.split('\n');
  if (lines.length <= CODE_LINES) return { text: code.trimEnd(), truncated: false };
  return { text: lines.slice(0, CODE_LINES).join('\n').trimEnd(), truncated: true };
}

function verdictLine(f: ArchitectureFacts): string {
  const warns = f.findings.filter((x) => x.severity === 'warn').length;
  if (warns === 0) return 'Clean';
  return `${warns} ${warns === 1 ? 'advisory' : 'advisories'}`;
}

export function pageHtml(f: ArchitectureFacts, siblings: ArchitectureFacts[]): string {
  const { info } = f;
  const canonical = `${SITE}/a/${info.key}.html`;
  const title = `${info.name}: layers, shapes and parameter count | Neurarch`;
  const description = `${info.name} as a verified graph: ${f.layerCount} layers, ${f.paramsHuman} parameters, every tensor shape propagated, and the PyTorch it exports. Open it on the canvas and edit it.`;
  const excerpt = codeExcerpt(f.code);
  const ld = {
    '@context': 'https://schema.org',
    '@type': 'TechArticle',
    headline: `${info.name} architecture`,
    description: info.description,
    url: canonical,
    isPartOf: { '@type': 'WebSite', name: 'Neurarch', url: SITE },
    about: { '@type': 'SoftwareSourceCode', name: info.name, programmingLanguage: 'Python', codeSampleType: 'full (external)' },
    ...(info.paper ? {
      citation: {
        '@type': 'ScholarlyArticle',
        name: info.paper.title,
        author: info.paper.authors,
        datePublished: String(info.paper.year),
        ...(paperUrl(info.paper) ? { url: paperUrl(info.paper) } : {}),
      },
    } : {}),
  };

  const related = siblings
    .filter((s) => s.info.key !== info.key && s.info.category === info.category)
    .slice(0, 4);

  return head(title, description, canonical,
    `  <script type="application/ld+json">${JSON.stringify(ld)}</script>\n`) + `
  <main>
    <p class="crumb"><a href="/a/">Architectures</a> / ${esc(info.category)}</p>
    <h1>${esc(info.icon)} ${esc(info.name)}</h1>
    <p style="margin:6px 0 18px;padding:10px 14px;border-radius:10px;background:#f1eeff;color:#3f3a5a;font-size:14px;line-height:1.45">Reference: a template from Neurarch&#39;s design app. For checking a change to a model you serve before it goes live, see <a href="/docs/cli#gate">the release gate</a>.</p>
    <p class="lead">${esc(info.description)}</p>
${info.paper ? `    <p class="sub">From ${paperUrl(info.paper)
      ? `<a href="${paperUrl(info.paper)}" target="_blank" rel="noopener">${esc(paperCite(info.paper))}</a>`
      : esc(paperCite(info.paper))}. This page is the graph, not the PDF: open it, edit it, verify it, export it.</p>` : ''}

    <div class="stats">
      <div class="stat"><div class="k">Layers</div><div class="v">${f.layerCount}</div></div>
      <div class="stat"><div class="k">Parameters</div><div class="v">${esc(f.paramsHuman)}</div></div>
      <div class="stat"><div class="k">Input</div><div class="v shape" style="font-size:15px">${esc(fmtShape(f.inputShape) || 'varies')}</div></div>
      <div class="stat"><div class="k">Output</div><div class="v shape" style="font-size:15px">${esc(fmtShape(f.outputShape) || 'varies')}</div></div>
      <div class="stat"><div class="k">Verifier</div><div class="v ${f.verdict === 'pass' ? 'ok' : 'warn'}">${esc(verdictLine(f))}</div></div>
    </div>
    <p class="sub">Every number on this page is computed from the graph by the same functions the app runs, not written by hand.</p>

    <div class="cta">
      <a class="open-app" href="/?template=${encodeURIComponent(info.folder)}">Open ${esc(info.name)} on the canvas</a>
      <span class="chip">Free, no account needed</span>
    </div>

    <h2>When to pick it</h2>
    <div class="card">${esc(info.whenToUse)}</div>

    <h2>Structure</h2>
    <p class="sub">${f.layerCount} layers. Output shapes are propagated from the input shape, batch dimension excluded.</p>
    <div class="table-wrap">
      <table>
        <thead><tr><th></th><th>Layer</th><th>Type</th><th>Parameters</th><th>Output shape</th></tr></thead>
        <tbody>
${f.layers.map((l) => `          <tr><td class="n">${l.index}</td><td>${esc(l.name)}</td><td>${esc(l.typeLabel)}</td><td class="mono">${esc(l.params)}</td><td class="mono shape">${esc(l.outShape)}</td></tr>`).join('\n')}
        </tbody>
      </table>
    </div>

    <h2>What the verifier says</h2>
    <p class="sub">The same ${STRUCTURAL_CHECKS} single-graph checks that run on every edit in the app, on this graph.</p>
    <div class="card">
${f.findings.length === 0
      ? `      <p style="margin:0">No finding. Shapes propagate end to end, every divisibility condition holds, and no advisory rule fires. <a href="/rules.html">See the checks</a>.</p>`
      : f.findings.map((x) => `      <div class="finding"><span class="sev ${x.severity}">${esc(x.severity)}</span><span>${esc(x.message)}${x.componentName ? ` <span class="rule">(${esc(x.componentName)})</span>` : ''}<br /><span class="rule">${esc(x.rule)}</span></span></div>`).join('\n')}
    </div>

    <h2>The PyTorch it exports</h2>
    <p class="sub">Generated from the graph above.${excerpt.truncated ? ` First ${CODE_LINES} lines; the app exports the whole file, plus the training loop, the data contract and a deploy bundle.` : ''}</p>
    <pre><code>${esc(excerpt.text)}</code></pre>

    <h2>For agents</h2>
    <div class="card">
      <p style="margin:0 0 8px">This architecture is machine-readable end to end. An agent can list the set, fetch this graph, edit it, and have the edit verified before any GPU time is spent.</p>
      <div class="chips">
        <a class="chip" href="/a/${esc(info.key)}.md">Markdown twin</a>
        <a class="chip" href="/a/index.json">Index JSON</a>
        <a class="chip" href="/templates/${esc(info.folder)}/model.json">This graph as JSON</a>
        <a class="chip" href="/docs/mcp.md">MCP server</a>
        <a class="chip" href="/developer.html">POST /api/v1/check</a>
      </div>
    </div>
${related.length === 0 ? '' : `
    <h2>Also in ${esc(info.category)}</h2>
    <div class="grid">
${related.map((r) => `      <a class="card" href="/a/${esc(r.info.key)}.html"><div class="c-title">${esc(r.info.icon)} ${esc(r.info.name)}</div><div class="c-sub">${esc(r.info.description.split(/[.(]/)[0].trim())}</div><div class="c-meta">${r.layerCount} layers · ${esc(r.paramsHuman)}</div></a>`).join('\n')}
    </div>`}
  </main>
` + FOOT;
}

// ── The markdown twin ────────────────────────────────────────────────────────

export function pageMarkdown(f: ArchitectureFacts): string {
  const { info } = f;
  const excerpt = codeExcerpt(f.code);
  const rows = f.layers
    .map((l) => `| ${l.index} | ${l.name} | ${l.typeLabel} | ${l.params || ''} | ${l.outShape || ''} |`)
    .join('\n');
  const findings = f.findings.length === 0
    ? 'No finding. Shapes propagate end to end and no advisory rule fires.'
    : f.findings.map((x) => `- **${x.severity}** \`${x.rule}\`${x.componentName ? ` at \`${x.componentName}\`` : ''}: ${x.message}`).join('\n');

  return `# ${info.name}

> ${info.description}

${info.whenToUse}

- Category: ${info.category}
${info.paper ? `- Paper: ${paperCite(info.paper)}${paperUrl(info.paper) ? ` (${paperUrl(info.paper)})` : ''}
` : ''}- Layers: ${f.layerCount}
- Parameters: ${f.paramsHuman}
- Input shape (batchless): ${fmtShape(f.inputShape) || 'varies'}
- Output shape: ${fmtShape(f.outputShape) || 'varies'}
- Verifier verdict: ${f.verdict}
- Graph JSON: ${SITE}/templates/${info.folder}/model.json
- Open on the canvas: ${SITE}/?template=${info.folder}

## Structure

| # | Layer | Type | Parameters | Output shape |
| --- | --- | --- | --- | --- |
${rows}

## Verifier findings

${findings}

## Exported PyTorch${excerpt.truncated ? ` (first ${CODE_LINES} lines)` : ''}

\`\`\`python
${excerpt.text}
\`\`\`

## Machine access

- Every architecture: ${SITE}/a/index.json
- Verify a graph of your own: \`POST ${API_BASE}/api/v1/check\` (see ${SITE}/developer.html)
- MCP server, so an agent edits the graph with the checks in the loop: ${SITE}/docs/mcp.md
`;
}

// ── The index ────────────────────────────────────────────────────────────────

export function indexJson(facts: ArchitectureFacts[]): string {
  return JSON.stringify({
    site: SITE,
    description: 'Ready-to-open neural network architectures. Each entry links a graph JSON an agent can fetch, edit, and submit to POST /api/v1/check.',
    count: facts.length,
    verify: `${API_BASE}/api/v1/check`,
    mcp: 'https://github.com/neurarch-ai/neurarch-mcp',
    architectures: facts.map((f) => ({
      key: f.info.key,
      name: f.info.name,
      category: f.info.category,
      paper: f.info.paper ?? null,
      description: f.info.description,
      whenToUse: f.info.whenToUse,
      layers: f.layerCount,
      params: f.params,
      paramsHuman: f.paramsHuman,
      inputShape: f.inputShape,
      outputShape: f.outputShape,
      verdict: f.verdict,
      findings: f.findings.map((x) => ({ rule: x.rule, severity: x.severity })),
      page: `${SITE}/a/${f.info.key}.html`,
      markdown: `${SITE}/a/${f.info.key}.md`,
      graph: `${SITE}/templates/${f.info.folder}/model.json`,
      openInApp: `${SITE}/?template=${f.info.folder}`,
    })),
  }, null, 2) + '\n';
}

export function indexHtml(facts: ArchitectureFacts[]): string {
  const canonical = `${SITE}/a/`;
  const cats = [...new Set(facts.map((f) => f.info.category))].sort();
  const total = facts.reduce((n, f) => n + f.layerCount, 0);
  const clean = facts.filter((f) => f.verdict === 'pass').length;
  return head(
    'Neural network architectures, ready to open and edit | Neurarch',
    `${facts.length} architectures as typed graphs: layer tables, propagated shapes, parameter counts and exported PyTorch. Open any of them on the canvas.`,
    canonical,
  ) + `
  <main>
    <h1>Architectures, ready to open</h1>
    <p style="margin:6px 0 18px;padding:10px 14px;border-radius:10px;background:#f1eeff;color:#3f3a5a;font-size:14px;line-height:1.45">Reference: templates from Neurarch&#39;s design app. For checking a change to a model you serve before it goes live, see <a href="/docs/cli#gate">the release gate</a>.</p>
    <p class="lead">${facts.length} architectures kept as typed graphs, not pictures: ${total} layers in total, every tensor shape propagated, ${clean} of them clean under all ${STRUCTURAL_CHECKS} single-graph checks. Open one on the canvas and it is yours to edit, verify and export.</p>

    <div class="chips" style="margin-bottom:6px">
${cats.map((c) => `      <a class="chip" href="#${c.toLowerCase().replace(/[^a-z0-9]+/g, '-')}">${esc(c)}</a>`).join('\n')}
      <a class="chip" href="/a/index.json">index.json</a>
    </div>

${cats.map((c) => {
    const list = facts.filter((f) => f.info.category === c);
    return `    <h2 id="${c.toLowerCase().replace(/[^a-z0-9]+/g, '-')}">${esc(c)}</h2>
    <div class="grid">
${list.map((f) => `      <a class="card" href="/a/${esc(f.info.key)}.html"><div class="c-title">${esc(f.info.icon)} ${esc(f.info.name)}</div><div class="c-sub">${esc(f.info.description.split(/[.(]/)[0].trim())}</div><div class="c-meta">${f.layerCount} layers · ${esc(f.paramsHuman)} · ${f.verdict === 'pass' ? 'clean' : verdictLine(f).toLowerCase()}</div></a>`).join('\n')}
    </div>`;
  }).join('\n\n')}

    <h2>For agents</h2>
    <div class="card">
      <p style="margin:0 0 8px">Every architecture here is a graph an agent can fetch and edit. <a href="/a/index.json">index.json</a> lists all ${facts.length} with the graph URL, the parameter count and the verifier's verdict; each has a <a href="/a/${esc(facts[0].info.key)}.md">markdown twin</a>. Send an edited graph to <code>POST /api/v1/check</code> and the same checks grade it, or run the <a href="/docs/mcp.md">MCP server</a> to keep them in the loop while the agent works.</p>
    </div>
  </main>
` + FOOT;
}

// ── Build ────────────────────────────────────────────────────────────────────

export function buildArchitecturePages(publicDir: string): BuildResult {
  const manifest = JSON.parse(
    fs.readFileSync(path.join(publicDir, 'templates', 'templates.json'), 'utf8'),
  ) as { templates: TemplateInfo[] };

  const facts: ArchitectureFacts[] = [];
  const skipped: BuildResult['skipped'] = [];

  for (const info of manifest.templates) {
    const modelPath = path.join(publicDir, 'templates', info.folder, 'model.json');
    if (!fs.existsSync(modelPath)) {
      skipped.push({ key: info.key, name: info.name, reason: 'no model.json' });
      continue;
    }
    const raw = JSON.parse(fs.readFileSync(modelPath, 'utf8')) as ModelArchitecture;
    const f = factsFor(info, raw);
    // A page saying "the verifier catches these before the GPU bill" cannot be
    // published for a graph our own verifier blocks. Skipping is the honest
    // failure: the template stays in the app, out of the public gallery, and
    // the build prints what to fix.
    if (f.verdict === 'fail') {
      const blockers = f.findings.filter((x) => x.severity === 'block').map((x) => x.rule).join(', ');
      skipped.push({ key: info.key, name: info.name, reason: `blocking finding: ${blockers}` });
      continue;
    }
    // `lintModelGraph` grades structure and never propagates a shape, so five
    // templates published here as clean while `buildPlan` — the verifier behind
    // /try, the bot and POST /api/v1/check — blocked them on a shape the page
    // was printing. A visitor arriving from this page and pasting the same
    // graph into the product got the opposite verdict. Publish only what the
    // whole verifier passes, so the two cannot drift apart again.
    const plan = buildPlan(f.model);
    if (plan.run.blockers.length > 0) {
      const titles = plan.run.blockers.map((b) => b.title).join(', ');
      skipped.push({ key: info.key, name: info.name, reason: `plan blocker: ${titles}` });
      continue;
    }
    facts.push(f);
  }

  const files: Record<string, string> = {
    'a/arch.css': STYLES,
    'a/analytics.js': ANALYTICS_JS,
    'a/index.html': indexHtml(facts),
    'a/index.json': indexJson(facts),
  };
  for (const f of facts) {
    files[`a/${f.info.key}.html`] = pageHtml(f, facts);
    files[`a/${f.info.key}.md`] = pageMarkdown(f);
  }
  return { files, facts, skipped };
}

/** Rewrite the generated block of `sitemap.xml` in place, leaving the
 *  hand-written entries above and below it untouched. */
export const SITEMAP_START = '  <!-- architectures:start (generated by scripts/architecture-pages.ts) -->';
export const SITEMAP_END = '  <!-- architectures:end -->';

export function sitemapWith(existing: string, facts: ArchitectureFacts[]): string {
  const block = [
    SITEMAP_START,
    `  <url>\n    <loc>${SITE}/a/</loc>\n    <changefreq>weekly</changefreq>\n    <priority>0.9</priority>\n  </url>`,
    ...facts.map((f) =>
      `  <url>\n    <loc>${SITE}/a/${f.info.key}.html</loc>\n    <changefreq>monthly</changefreq>\n    <priority>0.7</priority>\n  </url>`),
    SITEMAP_END,
  ].join('\n');

  const startAt = existing.indexOf(SITEMAP_START);
  if (startAt !== -1) {
    const endAt = existing.indexOf(SITEMAP_END);
    return existing.slice(0, startAt) + block + existing.slice(endAt + SITEMAP_END.length);
  }
  return existing.replace('</urlset>', `${block}\n</urlset>`);
}
