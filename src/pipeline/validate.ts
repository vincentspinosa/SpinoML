/**
 * Validation without data: simulate every step's
 * schemaEffect and report per-step errors — missing column, wrong type,
 * target dropped, missing values before a step that refuses them,
 * fitting on all rows after a split, more than one split.
 */
import { validateParams, resolveParams } from "../core/params";
import type { Role, RoleMap } from "../dataset/roles";
import { getOperation, hasOperation } from "./registry";
import type { DatasetSchema } from "./schema";
import { isEmptySelector, resolveSelector } from "./selector";
import type { Pipeline } from "./spec";

export interface StepValidation {
  stepId: string;
  opId: string;
  errors: string[];
  warnings: string[];
  /** Column names the selector would resolve to at this point. */
  resolvedColumns: string[];
}

export interface PipelineValidation {
  ok: boolean;
  steps: StepValidation[];
  finalSchema: DatasetSchema;
  finalRoles: RoleMap;
}

function reconcileSchemaRoles(prev: RoleMap, schema: DatasetSchema, extra?: Record<string, Role>): RoleMap {
  const out: Record<string, Role> = {};
  for (const c of schema.columns) out[c.id] = extra?.[c.id] ?? prev[c.id] ?? "feature";
  return out;
}

export function validatePipeline(pipeline: Pipeline, schema: DatasetSchema, roles: RoleMap): PipelineValidation {
  let cur = schema;
  let curRoles = reconcileSchemaRoles(roles, schema);
  let splitSeen = false;
  const steps: StepValidation[] = [];
  for (const step of pipeline.steps) {
    const v: StepValidation = { stepId: step.id, opId: step.opId, errors: [], warnings: [], resolvedColumns: [] };
    steps.push(v);
    if (!step.enabled) continue;
    if (!hasOperation(step.opId)) {
      v.errors.push(`Unknown operation "${step.opId}".`);
      continue;
    }
    const op = getOperation(step.opId);
    if (op.version !== step.opVersion) v.errors.push(`Written for v${step.opVersion}; this build has v${op.version}.`);
    const perr = validateParams(op.params, step.params);
    v.errors.push(...perr);
    if (perr.length) continue;
    const params = resolveParams(op.params, step.params);
    let cols = cur.columns.slice(0, 0);
    if (op.columns) {
      const sel = resolveSelector(step.columns, cur, curRoles, true);
      if (op.columns.noneIsAll && isEmptySelector(step.columns)) sel.columns = [...cur.columns];
      cols = sel.columns;
      v.resolvedColumns = cols.map((c) => c.name);
      const later = cur.open ? sel.unknownExplicit.length : 0;
      if (sel.unknownExplicit.length && !later) v.errors.push(`Columns not available at this step: ${sel.unknownExplicit.join(", ")}.`);
      if (sel.unresolvedRules.length) v.warnings.push(`Rules evaluated on data only: ${sel.unresolvedRules.join("; ")}.`);
      if (sel.protectedByRole.length) {
        v.warnings.push(`${sel.protectedByRole.length} column(s) left out because of their role (${[...new Set(sel.protectedByRole.map((id) => curRoles[id]))].join(", ")}).`);
      }
      if (cols.length + later < op.columns.min) v.errors.push(`Needs at least ${op.columns.min} column(s); the selection gives ${cols.length}.`);
      if (op.columns.max !== undefined && cols.length > op.columns.max) v.errors.push(`Accepts at most ${op.columns.max} column(s); the selection gives ${cols.length}.`);
      if (op.columns.types) {
        for (const c of cols) if (!op.columns.types.includes(c.type)) v.errors.push(`"${c.name}" is ${c.type}; "${op.label}" needs ${op.columns.types.join(" / ")}.`);
      }
    }
    if (op.beforeSplitOnly && splitSeen) v.errors.push(`"${op.label}" mixes rows: place it before the split.`);
    if (op.kind === "split") {
      if (splitSeen) v.errors.push("Only one split step is allowed.");
      splitSeen = true;
    }
    if (op.kind === "fitted" && step.fitOn === "all" && splitSeen) {
      v.errors.push("Fits on all rows after a split: test rows would leak into the fitted state. Use fitOn \"train\".");
    }
    if (op.kind === "fitted" && !splitSeen) {
      v.warnings.push("Learns from the rows it is given. In train(), only from the training rows; if you run the script alone without a split, from every row: fine to explore, not to measure a model.");
    }
    if (v.errors.length) continue;
    try {
      const eff = op.schemaEffect(cur, cols, params, curRoles);
      v.errors.push(...(eff.errors ?? []));
      v.warnings.push(...(eff.warnings ?? []));
      const targetsBefore = cur.columns.filter((c) => curRoles[c.id] === "target").map((c) => c.id);
      const after = new Set(eff.schema.columns.map((c) => c.id));
      const dropped = targetsBefore.filter((id) => !after.has(id));
      if (dropped.length && !eff.roles) {
        const names = cur.columns.filter((c) => dropped.includes(c.id)).map((c) => c.name);
        v.errors.push(`Removes the target column ${names.map((n) => `"${n}"`).join(", ")}.`);
      }
      cur = cur.open ? { ...eff.schema, open: true } : eff.schema;
      curRoles = reconcileSchemaRoles(curRoles, cur, eff.roles);
    } catch (e) {
      v.errors.push(e instanceof Error ? e.message : String(e));
    }
  }
  return { ok: steps.every((s) => s.errors.length === 0), steps, finalSchema: cur, finalRoles: curRoles };
}
