/**
 * Multivariate outlier detection (Phase 5 part 2): Isolation Forest, Local
 * Outlier Factor, Mahalanobis distance — fitted on complete training rows.
 * A row with a missing selected value is not scored (missing flag / score).
 */
import type { CanonicalDataset, ColumnData } from "../../dataset/types";
import type { EngineExports } from "../../engine/types";
import { FACTORY_IFOREST, fitIsolationForest, scoreIsolationForest, type IForestFitResult } from "../../engine/iforest-api";
import { lofFit, lofScore, mahalanobisDist, mahalanobisFit, type LofFit } from "../../engine/prep2-api";
import { chi2Ppf } from "../../engine/stats-api";
import { quantileType7 } from "../../engine/api";
import { seedOf, type ParamSpec, type ParamValues } from "../../core/params";
import type { OperationSpec, OpContext } from "../spec";
import { NUMERIC_TYPES } from "../schema";
import { newColumn, numericOf, pyList, rebuild, sortedValid, uniqueName } from "./util";

const PARAMS: ParamSpec[] = [
  { name: "method", type: "enum", default: "isolation_forest", choices: ["isolation_forest", "lof", "mahalanobis"], basic: true },
  { name: "contamination", type: "number", default: null, nullable: true, min: 0, max: 0.5, exclusiveMin: true, doc: "Expected outlier share; empty = automatic threshold (IF: sklearn 'auto'; LOF: factor > 1.5; Mahalanobis: χ² quantile)." },
  { name: "nNeighbors", type: "int", default: 20, min: 1, dependsOn: { name: "method", values: ["lof"] } },
  { name: "chi2Quantile", type: "number", default: 0.975, min: 0.5, max: 0.99999, dependsOn: { name: "method", values: ["mahalanobis"] } },
  { name: "nEstimators", type: "int", default: FACTORY_IFOREST.nEstimators, min: 1, dependsOn: { name: "method", values: ["isolation_forest"] } },
  { name: "seed", type: "seed", default: "0" },
];

interface MvState {
  method: string;
  threshold: number;
  iforest?: IForestFitResult;
  lof?: LofFit;
  /** LOF of training rows (self excluded), by row id, for the fit dataset. */
  trainScores?: Record<string, number>;
  fitFingerprint?: string;
  mahal?: { mean: number[]; precision: number[] };
}

function complete(cols: ColumnData[], rows: number[]): { X: number[]; rows: number[] } {
  const num = cols.map(numericOf);
  const keep = rows.filter((i) => num.every((c) => c.valid[i]));
  const X: number[] = [];
  for (const i of keep) for (const c of num) X.push(c.values[i]!);
  return { X, rows: keep };
}

function fitMv(ds: CanonicalDataset, cols: ColumnData[], p: ParamValues, ctx: OpContext): MvState {
  const ex = ctx.exports;
  const k = cols.length;
  const { X, rows } = complete(cols, ctx.fitRows);
  const m = rows.length;
  if (m < 3) throw new Error("Fewer than 3 complete training rows.");
  const c = p.contamination as number | null;
  const thresholdFrom = (scores: number[], auto: number) =>
    c === null ? auto : quantileType7(ex, sortedValid(ex, scores, scores.map(() => true)), 1 - c);
  if (p.method === "isolation_forest") {
    const f = fitIsolationForest(ex, X, k, { nEstimators: p.nEstimators as number, contamination: c ?? "auto", seed: seedOf(p.seed) });
    return { method: "isolation_forest", threshold: 0, iforest: f };
  }
  if (p.method === "lof") {
    const nn = Math.min(p.nNeighbors as number, m - 1);
    const f = lofFit(ex, X, m, k, nn);
    const trainScores: Record<string, number> = {};
    rows.forEach((i, r) => (trainScores[ds.rowIds[i]!] = f.lof[r]!));
    return { method: "lof", threshold: thresholdFrom(f.lof, 1.5), lof: f, trainScores, fitFingerprint: ds.fingerprint };
  }
  const f = mahalanobisFit(ex, X, m, k);
  const d = mahalanobisDist(ex, X, X.map(() => true), m, k, f).values;
  return { method: "mahalanobis", threshold: thresholdFrom(d, chi2Ppf(ex, p.chi2Quantile as number, k)), mahal: f };
}

/** Score (higher = more outlying) and outlier flag per row; rows with missing values → null. */
function scoreMv(ex: EngineExports, ds: CanonicalDataset, cols: ColumnData[], st: MvState): Array<{ score: number; out: boolean } | null> {
  const all = ds.rowIds.map((_, i) => i);
  const { X, rows } = complete(cols, all);
  const k = cols.length;
  const res: Array<{ score: number; out: boolean } | null> = all.map(() => null);
  if (!rows.length) return res;
  if (st.method === "isolation_forest") {
    const s = scoreIsolationForest(ex, X, st.iforest!);
    rows.forEach((i, r) => (res[i] = { score: -s.decision[r]!, out: s.predictions[r] === -1 }));
  } else if (st.method === "lof") {
    const novel = scoreMvLof(ex, ds, X, rows, st);
    rows.forEach((i, r) => (res[i] = { score: novel[r]!, out: novel[r]! > st.threshold }));
  } else {
    const d = mahalanobisDist(ex, X, X.map(() => true), rows.length, k, st.mahal!).values;
    rows.forEach((i, r) => (res[i] = { score: d[r]!, out: d[r]! > st.threshold }));
  }
  return res;
}

function scoreMvLof(ex: EngineExports, ds: CanonicalDataset, X: number[], rows: number[], st: MvState): number[] {
  const k = st.lof!.p;
  const sameData = ds.fingerprint === st.fitFingerprint;
  const novelIdx = rows.map((i, r) => (sameData && st.trainScores![ds.rowIds[i]!] !== undefined ? -1 : r)).filter((r) => r >= 0);
  const Q: number[] = [];
  for (const r of novelIdx) for (let j = 0; j < k; j++) Q.push(X[r * k + j]!);
  const novel = novelIdx.length ? lofScore(ex, st.lof!, Q, novelIdx.length) : [];
  const out = rows.map((i) => (sameData ? (st.trainScores![ds.rowIds[i]!] ?? NaN) : NaN));
  novelIdx.forEach((r, t) => (out[r] = novel[t]!));
  return out;
}

const DOC = {
  formula:
    "Isolation Forest: mean path length (sklearn score); LOF: local reachability density ratio, k neighbours; Mahalanobis: (x − μ)ᵀ Σ⁻¹ (x − μ) with the training covariance, threshold χ²_p quantile.",
  reference: "sklearn.ensemble.IsolationForest / sklearn.neighbors.LocalOutlierFactor / sklearn.covariance.EmpiricalCovariance.mahalanobis",
};

const flagOp: OperationSpec = {
  id: "outliers_multivariate",
  version: 1,
  family: "outliers",
  label: "Multivariate outliers (flag / score)",
  doc: {
    summary: "Detect unusual ROWS from several columns together (Isolation Forest, Local Outlier Factor or Mahalanobis distance) learned on training rows; add a 0/1 flag and/or a score column.",
    ...DOC,
    notes: "To remove the rows, use “Remove multivariate outlier rows”. LOF stores the training rows (needed to score new data).",
  },
  params: [...PARAMS, { name: "output", type: "enum", default: "flag", choices: ["flag", "score", "both"], basic: true }],
  columns: { min: 1, types: NUMERIC_TYPES },
  kind: "fitted",
  fit: (ds, cols, p, ctx) => fitMv(ds, cols, p, ctx),
  async apply(ds, cols, p, state, ctx) {
    const res = scoreMv(ctx.exports, ds, cols, state as MvState);
    const taken = new Set(ds.columns.map((c) => c.meta.name));
    const extra: ColumnData[] = [];
    const valid = res.map((r) => r !== null);
    if (p.output !== "score") {
      const name = uniqueName("outlier", taken);
      taken.add(name);
      extra.push(newColumn("mv:outlier", name, "Float", res.map((r) => (r?.out ? 1 : 0)), valid));
    }
    if (p.output !== "flag") {
      extra.push(newColumn("mv:score", uniqueName("outlier_score", taken), "Float", res.map((r) => r?.score ?? 0), valid));
    }
    return {
      dataset: await rebuild(ds, { insertAfter: new Map([["", extra]]) }),
      diagnostics: { flagged: res.filter((r) => r?.out).length, threshold: (state as MvState).threshold },
    };
  },
  schemaEffect(schema, _c, p) {
    const taken = new Set(schema.columns.map((c) => c.name));
    const add = [];
    if (p.output !== "score") {
      const n = uniqueName("outlier", taken);
      taken.add(n);
      add.push({ id: "mv:outlier", name: n, type: "Float" as const });
    }
    if (p.output !== "flag") add.push({ id: "mv:score", name: uniqueName("outlier_score", taken), type: "Float" as const });
    return { schema: { ...schema, columns: [...schema.columns, ...add] } };
  },
  codegen: (cols, p) => [
    `_cols = ${pyList(cols)}`,
    p.method === "isolation_forest"
      ? `from sklearn.ensemble import IsolationForest; _m = IsolationForest(n_estimators=${p.nEstimators}, contamination=${p.contamination ?? '"auto"'}, random_state=${p.seed}).fit(df.loc[is_train, _cols].dropna()); df["outlier"] = (_m.predict(df[_cols].fillna(0)) == -1).astype(float)  # rows with missing values: not scored in SpinoML`
      : p.method === "lof"
        ? `from sklearn.neighbors import LocalOutlierFactor; _m = LocalOutlierFactor(n_neighbors=${p.nNeighbors}, novelty=True).fit(df.loc[is_train, _cols].dropna()); df["outlier_score"] = -_m.score_samples(df[_cols].fillna(0))`
        : `from sklearn.covariance import EmpiricalCovariance; from scipy.stats import chi2; _m = EmpiricalCovariance().fit(df.loc[is_train, _cols].dropna()); df["outlier_score"] = _m.mahalanobis(df[_cols].fillna(0)); df["outlier"] = (df["outlier_score"] > chi2.ppf(${p.chi2Quantile}, len(_cols))).astype(float)`,
  ],
};

const removeOp: OperationSpec = {
  id: "outliers_multivariate_remove",
  version: 1,
  family: "outliers",
  label: "Remove multivariate outlier rows",
  doc: { summary: "Remove the training rows flagged by Isolation Forest, LOF or Mahalanobis (learned on training rows; validation and test rows are kept).", ...DOC, notes: "Training-only: skipped on new data." },
  params: PARAMS,
  columns: { min: 1, types: NUMERIC_TYPES },
  kind: "fitted",
  trainingOnly: true,
  fit: (ds, cols, p, ctx) => fitMv(ds, cols, p, ctx),
  async apply(ds, cols, _p, state, ctx) {
    const res = scoreMv(ctx.exports, ds, cols, state as MvState);
    // Only training rows are removed: validation / test rows stand for new data, where this step is skipped.
    const fit = new Set(ctx.fitRows);
    const rows = ds.rowIds.map((_, i) => i).filter((i) => !res[i]?.out || !fit.has(i));
    return { dataset: await rebuild(ds, { rows }), diagnostics: { removed: ds.rowIds.length - rows.length } };
  },
  schemaEffect: (schema) => ({ schema }),
};

export const outlierOps2: OperationSpec[] = [flagOp, removeOp];
