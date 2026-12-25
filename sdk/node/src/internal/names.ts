/**
 * SDK names (snake_case parameters and fields) ↔ engine names (camelCase), SDK Implementation §18.1.
 * The per-scope maps are generated from the registries (names.generated.ts) and checked one-to-one
 * at generation time. Files keep the engine's camelCase keys, so they round-trip with No-Code.
 */
import { ALGORITHM_PARAMS, OPERATION_PARAMS } from "./names.generated";

/** classWeight → class_weight (an underscore before each capital but a first one: C → c). */
export function snakeOf(camel: string): string {
  return camel.replace(/(?!^)[A-Z]/g, (c) => `_${c.toLowerCase()}`).toLowerCase();
}

/** class_weight → classWeight. */
export function camelOf(snake: string): string {
  return snake.replace(/_([a-z0-9])/g, (_m, c: string) => c.toUpperCase());
}

/** A two-way name map of one scope (an algorithm's or an operation's parameters). */
export interface NameMap {
  /** SDK name → engine name. */
  readonly toEngine: Readonly<Record<string, string>>;
  /** Engine name → SDK name. */
  readonly toSdk: Readonly<Record<string, string>>;
}

function twoWay(toEngine: Readonly<Record<string, string>>): NameMap {
  return { toEngine, toSdk: Object.fromEntries(Object.entries(toEngine).map(([s, c]) => [c, s])) };
}

const cache = new Map<string, NameMap>();
function scoped(kind: "algorithm" | "operation", id: string, table: Readonly<Record<string, Readonly<Record<string, string>>>>): NameMap {
  const key = `${kind}:${id}`;
  let m = cache.get(key);
  if (!m) {
    const t = table[id];
    if (!t) throw new Error(`No ${kind} "${id}" in the generated names (run \`npm run sdk:gen\`).`);
    m = twoWay(t);
    cache.set(key, m);
  }
  return m;
}

export const algorithmNames = (algorithmId: string): NameMap => scoped("algorithm", algorithmId, ALGORITHM_PARAMS);
export const operationNames = (opId: string): NameMap => scoped("operation", opId, OPERATION_PARAMS);

/** An object's keys turned into SDK names (keys a map does not know: `snakeOf`). Values unchanged. */
export function toSdkKeys(values: Readonly<Record<string, unknown>>, map?: NameMap): Record<string, unknown> {
  return Object.fromEntries(Object.entries(values).map(([k, v]) => [map?.toSdk[k] ?? snakeOf(k), v]));
}
