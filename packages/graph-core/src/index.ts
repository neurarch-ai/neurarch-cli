/**
 * @neurarch/graph-core — shared, dependency-free definition of the Neurarch
 * model graph, consumed by the Neurarch app and the neurarch-mcp server.
 *
 * Step 1 (this package as it stands): the serialized schema only. The pure
 * analyzers (params, flops, impact, validate, ops) migrate here in later steps,
 * per docs/GRAPH_CORE_EXTRACTION.md.
 */
export * from './schema.js';
