/**
 * Model-based feature selection (engines plan 6.5), fitted on training rows only, built on the
 * algorithm registry: RFE, RFECV, sequential selection and SelectFromModel (scikit-learn 1.6
 * algorithms, src/models/selection.ts). Selected features are kept; the others are dropped by
 * name, so the fitted step applies to new data.
 */
import type { ColumnData } from "../../dataset/types";
import type { ParamSpec, ParamValues } from "../../core/params";
import type { OperationSpec, OpContext } from "../spec";
import { NUMERIC_TYPES } from "../schema";
import { numericOf, pyList, rebuild, stringsOf } from "./util";
import "../../models/specs";
import { getAlgorithm, listAlgorithms, resolveAlgorithmParams, type AlgorithmSpec } from "../../models/registry";
import { rfe, rfecv, SCORINGS, selectFromModel, sequentialSelect, type MatrixData, type Scoring } from "../../models/selection";

const ALGORITHMS = ["auto", ...listAlgorithms().filter((s) => s.needsTarget && s.supports.predictsNewData && s.id !== "calibrated").map((s) => s.id)];

const COMMON: ParamSpec[] = [
  { name: "algorithm", type: "enum", default: "auto", choices: ALGORITHMS, basic: true, doc: "Model used to judge the features. auto: random forest (classifier or regressor from the target)." },
  { name: "algorithmParams", type: "string", default: "{}", doc: "Model parameters as JSON; missing ones take their defaults." },
];
const SCORING: ParamSpec = { name: "scoring", type: "enum", default: "auto", choices: [...SCORINGS], doc: "auto: R² (regression) or accuracy (classification), as sklearn." };
const FOLDS: ParamSpec = { name: "cvFolds", type: "int", default: 5, min: 2, doc: "K-fold (stratified for classification), unshuffled as sklearn cv=5." };

function targetColumn(ds: Parameters<OperationSpec["apply"]>[0], ctx: OpContext): ColumnData {
  const t = ds.columns.filter((c) => ctx.roles[c.meta.id] === "target");
  if (t.length !== 1) throw new Error(`Model-based selection needs exactly one target column (role), found ${t.length}.`);
  return t[0]!;
}

function setup(ds: Parameters<OperationSpec["apply"]>[0], cols: ColumnData[], p: ParamValues, ctx: OpContext): { spec: AlgorithmSpec; params: ParamValues; data: MatrixData } {
  const t = targetColumn(ds, ctx);
  const numericTarget = NUMERIC_TYPES.includes(t.meta.storedType);
  const rows = ctx.fitRows.filter((i) => t.valid[i]);
  const id0 = p.algorithm as string;
  let spec: AlgorithmSpec;
  if (id0 === "auto") spec = getAlgorithm(numericTarget ? "random_forest_regressor" : "random_forest_classifier");
  else spec = getAlgorithm(id0);
  const clf = spec.family === "classification" || !numericTarget;
  if (spec.family === "regression" && spec.id !== "mlp" && clf) throw new Error(`${spec.label} is a regressor: the target "${t.meta.name}" is categorical.`);
  const num = cols.map(numericOf);
  const X: number[] = [];
  for (const i of rows) {
    for (let j = 0; j < cols.length; j++) {
      if (!num[j]!.valid[i]) throw new Error(`Model-based selection needs complete features: "${cols[j]!.meta.name}" has missing values (impute first).`);
      X.push(num[j]!.values[i]!);
    }
  }
  let y: number[];
  let task: MatrixData["task"] = "regression";
  let nClasses: number | undefined;
  if (!clf) y = rows.map((i) => numericOf(t).values[i]!);
  else {
    const keys = stringsOf(t);
    const uniq = [...new Set(rows.map((i) => keys[i]!))].sort((a, b) => (numericTarget ? Number(a) - Number(b) : a < b ? -1 : a > b ? 1 : 0));
    const idx = new Map(uniq.map((k, c) => [k, c]));
    y = rows.map((i) => idx.get(keys[i]!)!);
    nClasses = uniq.length;
    if (nClasses < 2) throw new Error("The target has a single class on the training rows.");
    task = nClasses === 2 ? "binary" : "multiclass";
  }
  let raw: Record<string, unknown>;
  try {
    raw = JSON.parse((p.algorithmParams as string) || "{}") as Record<string, unknown>;
  } catch {
    throw new Error("algorithmParams is not valid JSON.");
  }
  const params = resolveAlgorithmParams(spec, { ...(spec.params.some((q) => q.name === "seed") ? { seed: Number(ctx.seed % 1_000_000_007n) } : {}), ...raw } as never);
  return { spec, params, data: { X, nFeatures: cols.length, y, task, ...(nClasses !== undefined ? { nClasses } : {}) } };
}

async function applyDrop(ds: Parameters<OperationSpec["apply"]>[0], state: unknown) {
  const dropped = new Set((state as { dropped: string[] }).dropped);
  const remove = new Set(ds.columns.filter((c) => dropped.has(c.meta.name)).map((c) => c.meta.id));
  return { dataset: await rebuild(ds, { remove }), diagnostics: state as Record<string, unknown> };
}

const named = (cols: ColumnData[], v: number[]) => Object.fromEntries(cols.map((c, j) => [c.meta.name, v[j]]));
const result = (cols: ColumnData[], support: boolean[], extra: Record<string, unknown>) => ({
  selected: cols.filter((_, j) => support[j]).map((c) => c.meta.name),
  dropped: cols.filter((_, j) => !support[j]).map((c) => c.meta.name),
  ...extra,
});
const algoCode = (p: ParamValues) => `_est = make_estimator(${JSON.stringify(p.algorithm)}, ${p.algorithmParams || "{}"})  # sklearn estimator matching the algorithm`;
const COLUMNS = { min: 2, types: NUMERIC_TYPES };
const schemaEffect: OperationSpec["schemaEffect"] = (schema) => ({ schema, warnings: ["The kept features are known after the run."] });

const rfeOp: OperationSpec = {
  id: "rfe",
  version: 1,
  family: "select",
  label: "Recursive feature elimination",
  doc: { summary: "Fit the model, drop the least important features (coefficients² or impurity importances), refit, until the requested number remains.", reference: "sklearn.feature_selection.RFE" },
  params: [...COMMON, { name: "nFeatures", type: "number", default: 0.5, min: 0, exclusiveMin: true, basic: true, doc: "Features to keep: a count, or a fraction (< 1) of the selected columns." }, { name: "step", type: "number", default: 1, min: 0, exclusiveMin: true, doc: "Features dropped per round: a count, or a fraction (< 1)." }],
  columns: COLUMNS,
  kind: "fitted",
  fit(ds, cols, p, ctx) {
    const { spec, params, data } = setup(ds, cols, p, ctx);
    const r = rfe(ctx.exports, spec, params, data, { nFeaturesToSelect: p.nFeatures as number, step: p.step as number });
    return result(cols, r.support, { algorithm: spec.id, ranking: named(cols, r.ranking) });
  },
  apply: (ds, _c, _p, state) => applyDrop(ds, state),
  schemaEffect,
  codegen: (cols, p) => ["from sklearn.feature_selection import RFE", algoCode(p), `_cols = ${pyList(cols)}`, `_n = ${p.nFeatures}`, `_s = RFE(_est, n_features_to_select=_n, step=${p.step}).fit(df.loc[is_train, _cols], df.loc[is_train, target])`, "df = df.drop(columns=[c for c, k in zip(_cols, _s.support_) if not k])"],
};

const rfecvOp: OperationSpec = {
  id: "rfecv",
  version: 1,
  family: "select",
  label: "Recursive feature elimination with cross-validation",
  doc: { summary: "RFE in each training fold, scoring every feature count on the held-out fold; keeps the count with the best summed score (the fewest features on ties), then runs RFE on all training rows.", reference: "sklearn.feature_selection.RFECV" },
  params: [...COMMON, { name: "step", type: "number", default: 1, min: 0, exclusiveMin: true }, { name: "minFeatures", type: "int", default: 1, min: 1 }, FOLDS, SCORING],
  columns: COLUMNS,
  kind: "fitted",
  fit(ds, cols, p, ctx) {
    const { spec, params, data } = setup(ds, cols, p, ctx);
    const r = rfecv(ctx.exports, spec, params, data, { step: p.step as number, minFeaturesToSelect: p.minFeatures as number, nFolds: p.cvFolds as number, scoring: p.scoring as Scoring });
    return result(cols, r.support, { algorithm: spec.id, nFeatures: r.nFeatures, ranking: named(cols, r.ranking), cvResults: r.cvResults });
  },
  apply: (ds, _c, _p, state) => applyDrop(ds, state),
  schemaEffect,
  codegen: (cols, p) => ["from sklearn.feature_selection import RFECV", algoCode(p), `_cols = ${pyList(cols)}`, `_s = RFECV(_est, step=${p.step}, min_features_to_select=${p.minFeatures}, cv=${p.cvFolds}${p.scoring === "auto" ? "" : `, scoring=${JSON.stringify(p.scoring)}`}).fit(df.loc[is_train, _cols], df.loc[is_train, target])`, "df = df.drop(columns=[c for c, k in zip(_cols, _s.support_) if not k])"],
};

const sequentialOp: OperationSpec = {
  id: "sequential_select",
  version: 1,
  family: "select",
  label: "Sequential feature selection",
  doc: { summary: "Greedy forward (add) or backward (remove) selection: at each round the feature whose addition or removal gives the best cross-validated score.", reference: "sklearn.feature_selection.SequentialFeatureSelector" },
  params: [
    ...COMMON,
    { name: "direction", type: "enum", default: "forward", choices: ["forward", "backward"], basic: true },
    { name: "nFeatures", type: "number", default: 0.5, min: 0, basic: true, doc: "Features to keep: a count, a fraction (< 1), or 0 = automatic (stop when the score gains less than tol)." },
    { name: "tol", type: "number", default: 0, doc: "Automatic mode only: minimum score gain to continue (may be negative for backward)." },
    FOLDS,
    SCORING,
  ],
  columns: COLUMNS,
  kind: "fitted",
  fit(ds, cols, p, ctx) {
    const { spec, params, data } = setup(ds, cols, p, ctx);
    const auto = (p.nFeatures as number) === 0;
    const r = sequentialSelect(ctx.exports, spec, params, data, { direction: p.direction as "forward" | "backward", nFeaturesToSelect: auto ? "auto" : (p.nFeatures as number), tol: auto ? (p.tol as number) : null, nFolds: p.cvFolds as number, scoring: p.scoring as Scoring });
    return result(cols, r.support, { algorithm: spec.id, history: r.history.map((h) => ({ feature: cols[h.feature]!.meta.name, score: h.score })) });
  },
  apply: (ds, _c, _p, state) => applyDrop(ds, state),
  schemaEffect,
  codegen: (cols, p) => ["from sklearn.feature_selection import SequentialFeatureSelector", algoCode(p), `_cols = ${pyList(cols)}`, `_s = SequentialFeatureSelector(_est, n_features_to_select=${(p.nFeatures as number) === 0 ? '"auto"' : p.nFeatures}${(p.nFeatures as number) === 0 ? `, tol=${p.tol}` : ""}, direction=${JSON.stringify(p.direction)}, cv=${p.cvFolds}).fit(df.loc[is_train, _cols], df.loc[is_train, target])`, "df = df.drop(columns=[c for c, k in zip(_cols, _s.get_support()) if not k])"],
};

const fromModelOp: OperationSpec = {
  id: "select_from_model",
  version: 1,
  family: "select",
  label: "Select features from a model",
  doc: { summary: "Fit the model once and keep the features whose importance (|coefficient| summed over classes, or impurity importance) reaches the threshold.", reference: "sklearn.feature_selection.SelectFromModel" },
  params: [...COMMON, { name: "threshold", type: "string", default: "auto", basic: true, doc: "auto (1e-5 for L1 models, else mean), mean, median, 1.5*mean, or a number." }, { name: "maxFeatures", type: "int", default: 0, min: 0, doc: "Keep at most this many (0 = no limit)." }],
  columns: COLUMNS,
  kind: "fitted",
  fit(ds, cols, p, ctx) {
    const { spec, params, data } = setup(ds, cols, p, ctx);
    const max = p.maxFeatures as number;
    const r = selectFromModel(ctx.exports, spec, params, data, { threshold: p.threshold as string, maxFeatures: max > 0 ? max : null });
    return result(cols, r.support, { algorithm: spec.id, threshold: r.threshold, importances: named(cols, r.importances) });
  },
  apply: (ds, _c, _p, state) => applyDrop(ds, state),
  schemaEffect,
  codegen: (cols, p) => ["from sklearn.feature_selection import SelectFromModel", algoCode(p), `_cols = ${pyList(cols)}`, `_s = SelectFromModel(_est${p.threshold === "auto" ? "" : `, threshold=${JSON.stringify(p.threshold)}`}${(p.maxFeatures as number) > 0 ? `, max_features=${p.maxFeatures}` : ""}).fit(df.loc[is_train, _cols], df.loc[is_train, target])`, "df = df.drop(columns=[c for c, k in zip(_cols, _s.get_support()) if not k])"],
};

export const selectModelOps: OperationSpec[] = [rfeOp, rfecvOp, sequentialOp, fromModelOp];
