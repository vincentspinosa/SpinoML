/** Operation registry: the single list of preprocessing operations. */
import type { OperationSpec } from "./spec";
import { summaryWithNames, withHelp } from "../core/help";

const REGISTRY = new Map<string, OperationSpec>();

export function registerOperation(spec: OperationSpec): void {
  if (REGISTRY.has(spec.id)) throw new Error(`Operation already registered: ${spec.id}`);
  for (const p of spec.params) {
    if (!/^[a-zA-Z][a-zA-Z0-9_]*$/.test(p.name)) throw new Error(`${spec.id}: bad parameter name ${p.name}`);
  }
  REGISTRY.set(spec.id, { ...spec, doc: { ...spec.doc, summary: summaryWithNames(spec.id, spec.doc.summary) }, params: withHelp(spec.id, spec.params) });
}

export function getOperation(id: string): OperationSpec {
  const s = REGISTRY.get(id);
  if (!s) throw new Error(`Unknown operation: ${id}`);
  return s;
}

/** The step makes another table: joined columns, the rows of several datasets, or one row for each group. */
export const makesTable = (op: OperationSpec): boolean => !!op.beforeSplitOnly || op.params.some((p) => p.type === "dataset" || p.type === "datasets");

export function hasOperation(id: string): boolean {
  return REGISTRY.has(id);
}

export function listOperations(): OperationSpec[] {
  return [...REGISTRY.values()];
}
