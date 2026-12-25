/** Operation registry: the single list of preprocessing operations. */
import type { OperationSpec, OpFamily } from "./spec";

const REGISTRY = new Map<string, OperationSpec>();

export function registerOperation(spec: OperationSpec): void {
  if (REGISTRY.has(spec.id)) throw new Error(`Operation already registered: ${spec.id}`);
  for (const p of spec.params) {
    if (!/^[a-zA-Z][a-zA-Z0-9_]*$/.test(p.name)) throw new Error(`${spec.id}: bad parameter name ${p.name}`);
  }
  REGISTRY.set(spec.id, spec);
}

export function getOperation(id: string): OperationSpec {
  const s = REGISTRY.get(id);
  if (!s) throw new Error(`Unknown operation: ${id}`);
  return s;
}

export function hasOperation(id: string): boolean {
  return REGISTRY.has(id);
}

export function listOperations(family?: OpFamily): OperationSpec[] {
  const all = [...REGISTRY.values()];
  return family ? all.filter((s) => s.family === family) : all;
}
