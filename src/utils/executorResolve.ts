/**
 * executorResolve: the name/type resolution semantics of the agent action
 * executor (`modelStore.applyAgentActions`), extracted so preview surfaces
 * (guardrail gates, the shape-inference sandbox) simulate EXACTLY what the
 * executor will do when the plan lands.
 *
 * The executor's own copies live as closures inside `applyAgentActions`
 * (src/store/modelStore.ts, `findByName` / `uniqueName` /
 * `normalizeComponentType`). Keep the two in lock-step when editing either
 * side: divergence means a preview approves a different topology than the
 * one the apply actually produces.
 */
import { resolveComponentType } from '@neurarch/graph-core';
import { componentRegistry } from '@/components/MLComponents/componentRegistry';

/**
 * Mirror of the executor's `normalizeComponentType`.
 *
 * It is now literally the same function: `resolveComponentType` in
 * `@neurarch/graph-core`, which is what `modelStore.applyAgentActions` calls.
 * It used to be a re-implementation, and it had drifted in the worst available
 * way (found 2026-09-04): the old longest-substring rule resolved `maxPool2d`
 * to **`adaptiveMaxPool2d`**, a different layer that takes an output size
 * rather than a kernel and stride. graph-core was fixed for exactly this and
 * this copy was left behind.
 *
 * The consequence was not a cosmetic mismatch. These are the PREVIEW surfaces:
 * the guardrail gates and the shape-inference sandbox. So an agent emitting
 * `maxPool2d` had its plan checked as adaptive pooling and applied as max
 * pooling, which is the one thing this module's header says must never happen.
 * A gate that checks a different graph from the one that lands is worse than
 * no gate, because it reports on something nobody is going to run.
 *
 * The registry fallback is kept underneath: graph-core knows `COMPONENT_TYPES`
 * and this app's `componentRegistry` is the surface that actually has to hold
 * the type, so a type the schema has and the registry does not should still
 * resolve to nothing rather than to a confident wrong answer.
 */
export function normalizeComponentType(raw: string): string {
  const resolved = resolveComponentType(raw);
  if (resolved && resolved in componentRegistry) return resolved;
  if (raw in componentRegistry) return raw;
  return raw; // unknown; the executor errors on this
}

/**
 * Mirror of the executor's `uniqueName`: adding "relu" when "relu" exists
 * yields "relu_1", then "relu_2", ... `takenLower` must hold LOWERCASE names
 * (the executor's name map is keyed lowercase).
 */
export function uniqueNameIn(base: string, takenLower: ReadonlySet<string>): string {
  if (!takenLower.has(base.toLowerCase())) return base;
  let i = 1;
  while (takenLower.has(`${base}_${i}`.toLowerCase())) i++;
  return `${base}_${i}`;
}
