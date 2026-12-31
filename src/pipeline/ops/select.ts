/**
 * Feature selection, fitted on training rows only. The
 * target is found by role (never selected as a feature). Selection removes
 * the dropped columns; apply on new data removes the same columns by name.
 */
import * as fs from "../../engine/feature-select-api";
import { pearsonTest, StatsUndefinedError } from "../../engine/stats-api";
import type { OperationSpec, OpContext } from "../spec";
import { NUMERIC_TYPES } from "../schema";
import { numericOf, rebuild } from "./util";

/** Drop the columns named in state.dropped (portable across datasets). */
async function applyDrop(ds: Parameters<OperationSpec["apply"]>[0], state: unknown) {
  const dropped = new Set((state as { dropped: string[] }).dropped);
  const remove = new Set(ds.columns.filter((c) => dropped.has(c.meta.name)).map((c) => c.meta.id));
  return { dataset: await rebuild(ds, { remove }), diagnostics: state as Record<string, unknown> };
}

/** |r| between two columns on rows where both are present (Wasm Pearson). */
function absR(ctx: OpContext, a: { values: number[]; valid: boolean[] }, b: { values: number[]; valid: boolean[] }, rows: number[]): number {
  const both = rows.filter((i) => a.valid[i] && b.valid[i]);
  if (both.length < 3) return 0;
  try {
    return Math.abs(pearsonTest(ctx.exports, both.map((i) => a.values[i]!), both.map((i) => b.values[i]!)).coefficient);
  } catch (e) {
    if (e instanceof StatsUndefinedError) return 0;
    throw e;
  }
}

const correlationFilter: OperationSpec = {
  id: "correlation_filter",
  version: 1,
  family: "select",
  label: "Drop highly correlated features",
  doc: {
    summary: "For every pair of features with |r| above the threshold (training rows), drop one: the one LESS correlated with the target when a target exists, otherwise the later column.",
    formula: "Pairs processed from the highest |r|; the target is never a candidate (role).",
  },
  params: [{ name: "threshold", type: "number", default: fs.FACTORY_FEATURE_SELECT.corrThreshold, min: 0, max: 1, basic: true }],
  columns: { min: 2, types: NUMERIC_TYPES },
  kind: "fitted",
  fit(ds, cols, p, ctx) {
    const num = cols.map(numericOf);
    const rows = ctx.fitRows;
    const t = ds.columns.find((c) => ctx.roles[c.meta.id] === "target" && NUMERIC_TYPES.includes(c.meta.storedType));
    const tn = t ? numericOf(t) : null;
    const relevance = cols.map((_, j) => (tn ? absR(ctx, num[j]!, tn, rows) : 0));
    const pairs: Array<{ a: number; b: number; r: number }> = [];
    for (let a = 0; a < cols.length; a++) for (let b = a + 1; b < cols.length; b++) {
      const r = absR(ctx, num[a]!, num[b]!, rows);
      if (r > (p.threshold as number)) pairs.push({ a, b, r });
    }
    pairs.sort((x, y) => y.r - x.r || x.a - y.a || x.b - y.b);
    const dropped = new Set<number>();
    const reasons: string[] = [];
    for (const { a, b, r } of pairs) {
      if (dropped.has(a) || dropped.has(b)) continue;
      const drop = tn ? (relevance[a]! >= relevance[b]! ? b : a) : b;
      dropped.add(drop);
      reasons.push(`${cols[drop]!.meta.name} (|r| = ${r.toFixed(3)} with ${cols[drop === a ? b : a]!.meta.name})`);
    }
    return { dropped: [...dropped].map((j) => cols[j]!.meta.name), reasons, targetAware: !!tn };
  },
  apply: (ds, _c, _p, state) => applyDrop(ds, state),
  schemaEffect: (schema) => ({ schema, warnings: ["Dropped columns are known after the run."] }),
};

export const selectOps: OperationSpec[] = [correlationFilter];

