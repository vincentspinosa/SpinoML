/** Outlier operations: detection method × action (Audit 01 OUT-*), fitted on training rows. */
import type { ColumnData } from "../../dataset/types";
import type { EngineExports } from "../../engine/types";
import {
  FACTORY_OUTLIER,
  applyOutlierAction,
  detectOutliers,
  fitOutlierIqr,
  fitOutlierModZ,
  fitOutlierPercentile,
  fitOutlierZ,
  type OutlierFitState,
} from "../../engine/outliers-api";
import { quantileType7 } from "../../engine/api";
import type { ParamSpec, ParamValues } from "../../core/params";
import type { OperationSpec } from "../spec";
import { NUMERIC_TYPES } from "../schema";
import { derivedId, floatColumn, gather, newColumn, numericOf, pyList, rebuild, schemaInsertAfter, schemaReplaceType, sortedValid, uniqueName } from "./util";

const METHOD_PARAMS: ParamSpec[] = [
  { name: "method", type: "enum", default: "iqr", choices: ["z", "mod_z", "iqr", "percentile"], basic: true },
  { name: "zThreshold", type: "number", default: FACTORY_OUTLIER.zThreshold, min: 0, exclusiveMin: true, dependsOn: { name: "method", values: ["z"] } },
  { name: "modZThreshold", type: "number", default: FACTORY_OUTLIER.modZThreshold, min: 0, exclusiveMin: true, dependsOn: { name: "method", values: ["mod_z"] } },
  { name: "iqrMultiplier", type: "number", default: FACTORY_OUTLIER.iqrMult, min: 0, exclusiveMin: true, dependsOn: { name: "method", values: ["iqr"] } },
  { name: "percentileLow", type: "number", default: FACTORY_OUTLIER.percentileLo, min: 0, max: 1, dependsOn: { name: "method", values: ["percentile"] } },
  { name: "percentileHigh", type: "number", default: FACTORY_OUTLIER.percentileHi, min: 0, max: 1, dependsOn: { name: "method", values: ["percentile"] } },
];

interface OutState {
  bounds: OutlierFitState;
  median: number;
}

function fitOne(ex: EngineExports, v: number[], ok: boolean[], p: ParamValues): OutState {
  let bounds: OutlierFitState;
  switch (p.method) {
    case "z":
      bounds = fitOutlierZ(ex, v, ok, p.zThreshold as number);
      break;
    case "mod_z":
      bounds = fitOutlierModZ(ex, v, ok, p.modZThreshold as number);
      break;
    case "iqr":
      bounds = fitOutlierIqr(ex, v, ok, p.iqrMultiplier as number);
      break;
    default:
      if (!((p.percentileLow as number) < (p.percentileHigh as number))) throw new Error("percentileLow must be below percentileHigh.");
      bounds = fitOutlierPercentile(ex, v, ok, p.percentileLow as number, p.percentileHigh as number);
  }
  const sorted = sortedValid(ex, v, ok);
  return { bounds, median: sorted.length ? quantileType7(ex, sorted, 0.5) : 0 };
}

function fitAll(cols: ColumnData[], p: ParamValues, ex: EngineExports, rows: number[]): OutState[] {
  return cols.map((c) => {
    const { values, valid } = numericOf(c);
    return fitOne(ex, gather(values, rows), gather(valid, rows), p);
  });
}

const boundsDoc = "Bounds learned on training rows: z: |x − mean| / s > t (s: sample standard deviation, ddof 1); modified z (Iglewicz–Hoaglin): 0.6745·|x − median| / MAD > t; IQR: outside [Q1 − k·IQR, Q3 + k·IQR]; percentile: outside the training quantiles.";

const outliersTreat: OperationSpec = {
  id: "outliers",
  version: 1,
  family: "outliers",
  label: "Treat outliers",
  doc: {
    summary: "Detect values outside bounds learned on training rows and cap them, set them missing, replace them by the training median, or flag them.",
    formula: boundsDoc,
    notes: "To remove the rows instead, use “Remove outlier rows” (training rows only).",
  },
  params: [
    ...METHOD_PARAMS,
    { name: "action", type: "enum", default: "cap", choices: ["cap", "set_missing", "replace_median", "flag"], basic: true },
  ],
  columns: { min: 1, types: NUMERIC_TYPES },
  kind: "fitted",
  fit: (_ds, cols, p, ctx) => fitAll(cols, p, ctx.exports, ctx.fitRows),
  async apply(ds, cols, p, state, ctx) {
    const st = state as OutState[];
    const replace = new Map<string, ColumnData>();
    const insertAfter = new Map<string, ColumnData[]>();
    const taken = new Set(ds.columns.map((c) => c.meta.name));
    const counts: Record<string, number> = {};
    cols.forEach((c, k) => {
      const { values, valid } = numericOf(c);
      const flags = detectOutliers(ctx.exports, values, valid, st[k]!.bounds);
      counts[c.meta.name] = flags.filter(Boolean).length;
      if (p.action === "flag") {
        const name = uniqueName(`${c.meta.name}_outlier`, taken);
        taken.add(name);
        insertAfter.set(c.meta.id, [newColumn(derivedId(c.meta.id, "outlier"), name, "Float", flags.map((f) => (f ? 1 : 0)), flags.map(() => true))]);
        return;
      }
      const action = p.action === "cap" ? "cap" : p.action === "set_missing" ? "set_missing" : "replace";
      const out = applyOutlierAction(ctx.exports, values, valid, flags, action, st[k]!.bounds, st[k]!.median);
      replace.set(c.meta.id, floatColumn(c.meta, out.values, out.valid));
    });
    return { dataset: await rebuild(ds, { replace, insertAfter }), diagnostics: { outliers: counts } };
  },
  schemaEffect(schema, cols, p) {
    if (p.action === "flag") {
      const taken = new Set(schema.columns.map((c) => c.name));
      let next = schema;
      for (const c of cols) {
        const name = uniqueName(`${c.name}_outlier`, taken);
        taken.add(name);
        next = schemaInsertAfter(next, c.id, [{ id: derivedId(c.id, "outlier"), name, type: "Float", missingPct: 0 }]);
      }
      return { schema: next };
    }
    return { schema: schemaReplaceType(schema, cols.map((c) => c.id), "Float") };
  },
  codegen: (cols, p) => [
    `_cols = ${pyList(cols)}`,
    p.method === "iqr"
      ? `_q1, _q3 = df.loc[is_train, _cols].quantile(0.25), df.loc[is_train, _cols].quantile(0.75); _lo, _hi = _q1 - ${p.iqrMultiplier} * (_q3 - _q1), _q3 + ${p.iqrMultiplier} * (_q3 - _q1)`
      : p.method === "z"
        ? `_m, _s = df.loc[is_train, _cols].mean(), df.loc[is_train, _cols].std(ddof=1); _lo, _hi = _m - ${p.zThreshold} * _s, _m + ${p.zThreshold} * _s`
        : p.method === "percentile"
          ? `_lo, _hi = df.loc[is_train, _cols].quantile(${p.percentileLow}), df.loc[is_train, _cols].quantile(${p.percentileHigh})`
          : `_med = df.loc[is_train, _cols].median(); _mad = (df.loc[is_train, _cols] - _med).abs().median(); _lo, _hi = _med - ${p.modZThreshold} * _mad / 0.6745, _med + ${p.modZThreshold} * _mad / 0.6745`,
    p.action === "cap"
      ? "df[_cols] = df[_cols].clip(_lo, _hi, axis=1)"
      : p.action === "set_missing"
        ? "df[_cols] = df[_cols].mask((df[_cols] < _lo) | (df[_cols] > _hi))"
        : p.action === "replace_median"
          ? "df[_cols] = df[_cols].mask((df[_cols] < _lo) | (df[_cols] > _hi), df.loc[is_train, _cols].median(), axis=1)"
          : "for _c in _cols: df[_c + '_outlier'] = ((df[_c] < _lo[_c]) | (df[_c] > _hi[_c])).astype(float)",
  ],
};

const outliersRemove: OperationSpec = {
  id: "outliers_remove_rows",
  version: 1,
  family: "outliers",
  label: "Remove outlier rows",
  doc: {
    summary: "Remove the training rows where any selected column is outside the bounds learned on training rows (validation and test rows are kept).",
    formula: boundsDoc,
    notes: "Training-only: skipped when the fitted pipeline is applied to new data (prediction keeps every row).",
  },
  params: METHOD_PARAMS,
  columns: { min: 1, types: NUMERIC_TYPES },
  kind: "fitted",
  trainingOnly: true,
  fit: (_ds, cols, p, ctx) => fitAll(cols, p, ctx.exports, ctx.fitRows),
  async apply(ds, cols, _p, state, ctx) {
    const st = state as OutState[];
    const drop = new Set<number>();
    cols.forEach((c, k) => {
      const { values, valid } = numericOf(c);
      detectOutliers(ctx.exports, values, valid, st[k]!.bounds).forEach((f, i) => f && drop.add(i));
    });
    // Only training rows are removed: validation / test rows stand for new data, where this step is skipped.
    const fit = new Set(ctx.fitRows);
    for (const i of [...drop]) if (!fit.has(i)) drop.delete(i);
    const keep = ds.rowIds.map((_, i) => i).filter((i) => !drop.has(i));
    return { dataset: await rebuild(ds, { rows: keep }), diagnostics: { removed: drop.size } };
  },
  schemaEffect: (schema) => ({ schema }),
  codegen: (cols, p) => [
    `_cols = ${pyList(cols)}`,
    p.method === "iqr"
      ? `_q1, _q3 = df.loc[is_train, _cols].quantile(0.25), df.loc[is_train, _cols].quantile(0.75); _lo, _hi = _q1 - ${p.iqrMultiplier} * (_q3 - _q1), _q3 + ${p.iqrMultiplier} * (_q3 - _q1)`
      : `# bounds for method ${p.method}: see "Treat outliers"`,
    "_keep = ~((df[_cols] < _lo) | (df[_cols] > _hi)).any(axis=1) | ~is_train  # training rows only",
    "df, is_train = df[_keep], is_train[_keep]",
  ],
};

export const outlierOps: OperationSpec[] = [outliersTreat, outliersRemove];
