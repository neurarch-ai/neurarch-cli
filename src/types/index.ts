/**
 * The Neurarch model-graph schema now lives in the shared, dependency-free
 * `@neurarch/graph-core` package, so the app and the neurarch-mcp server share
 * ONE definition and can never drift. This file re-exports it, so the ~240
 * call sites that import from `@/types` keep working unchanged.
 *
 * App-only, non-serialized types (UI/runtime state that never lands in a
 * `.neurarch.json`) may be added below and stay local — only the persisted
 * graph schema belongs in graph-core.
 *
 * See docs/GRAPH_CORE_EXTRACTION.md for the extraction plan.
 */
export * from '@neurarch/graph-core';
