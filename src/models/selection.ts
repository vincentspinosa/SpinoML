/**
 * Permutation importance on a numeric matrix, built on the algorithm registry (scikit-learn's algorithm,
 * step for step), and what the calibrated classifier shares with it: folds, fits on some rows and columns,
 * predictions in global class ids. Scores and reductions come from Wasm kernels; folds are index bookkeeping.
 */
import { freeAfter } from "../engine/memory";
import type { EngineExports } from "../engine/types";
import { variance } from "../engine/api";
import { classificationMetrics, regressionMetrics } from "../evaluation/basic-metrics";
import { apiMean } from "../preprocessing/ops/agg-wasm";
import { fisherYatesIndices } from "../preprocessing/splits/prng-shuffle";
import type { ParamValues } from "../core/params";
import type { AlgorithmSpec, PredictOutput } from "./registry";

export type MatrixTask = "regression" | "binary" | "multiclass";

export interface MatrixData {
  /** Row-major n × nFeatures, complete. */
  X: number[];
  nFeatures: number;
  /** Regression values or class ids 0..nClasses−1. */
  y: number[];
  task: MatrixTask;
  nClasses?: number;
  sampleWeights?: number[];
}

export type Scoring = "auto" | "r2" | "neg_mean_absolute_error" | "neg_root_mean_squared_error" | "accuracy" | "balanced_accuracy" | "neg_log_loss" | "roc_auc";

export interface Fold {
  train: number[];
  test: number[];
}

const nRowsOf = (d: MatrixData) => d.X.length / d.nFeatures;
const isClf = (t: MatrixTask) => t !== "regression";
const kOf = (d: MatrixData) => (isClf(d.task) ? (d.nClasses ?? d.y!.reduce((m, v) => Math.max(m, v), -1) + 1) : 0);

/**
 * K-fold (regression) or stratified K-fold (classification) = sklearn KFold / StratifiedKFold
 * (shuffle=False: identical folds; shuffle=True uses the Wasm PRNG). Indices ascending.
 */
export function matrixFolds(ex: EngineExports, y: number[], task: MatrixTask, nFolds = 5, options: { shuffle?: boolean; seed?: bigint } = {}): Fold[] {
  const n = y.length;
  if (!Number.isInteger(nFolds) || nFolds < 2) throw new Error("Cross-validation needs at least 2 folds.");
  if (n < nFolds) throw new Error(`Need at least ${nFolds} rows for ${nFolds}-fold cross-validation.`);
  const fold = new Array<number>(n).fill(0);
  if (!isClf(task)) {
    const order = options.shuffle ? fisherYatesIndices(ex, n, options.seed ?? 0n, "fold") : Array.from({ length: n }, (_, i) => i);
    let at = 0;
    for (let f = 0; f < nFolds; f++) {
      const size = Math.floor(n / nFolds) + (f < n % nFolds ? 1 : 0);
      for (let j = 0; j < size; j++) fold[order[at++]!] = f;
    }
  } else {
    // sklearn StratifiedKFold._make_test_folds: classes by first appearance; allocation from
    // the sorted labels taken every nFolds-th; each class's rows get consecutive folds.
    const firstSeen = new Map<number, number>();
    y.forEach((v) => firstSeen.has(v) || firstSeen.set(v, firstSeen.size));
    const enc = y.map((v) => firstSeen.get(v)!);
    const K = firstSeen.size;
    const counts = new Array<number>(K).fill(0);
    enc.forEach((c) => counts[c]!++);
    if (Math.max(...counts) < nFolds) throw new Error(`nFolds=${nFolds} is larger than the size of every class.`);
    const yOrder: number[] = [];
    counts.forEach((c, k) => {
      for (let i = 0; i < c; i++) yOrder.push(k);
    });
    const alloc = Array.from({ length: nFolds }, () => new Array<number>(K).fill(0));
    for (let f = 0; f < nFolds; f++) for (let i = f; i < n; i += nFolds) alloc[f]![yOrder[i]!]!++;
    for (let k = 0; k < K; k++) {
      let foldsForClass: number[] = [];
      for (let f = 0; f < nFolds; f++) for (let j = 0; j < alloc[f]![k]!; j++) foldsForClass.push(f);
      if (options.shuffle) {
        const perm = fisherYatesIndices(ex, foldsForClass.length, (options.seed ?? 0n) + BigInt(k) * 1_000_003n, "fold");
        foldsForClass = perm.map((i) => foldsForClass[i]!);
      }
      let at = 0;
      for (let i = 0; i < n; i++) if (enc[i] === k) fold[i] = foldsForClass[at++]!;
    }
  }
  return Array.from({ length: nFolds }, (_, f) => ({
    train: fold.flatMap((g, i) => (g === f ? [] : [i])),
    test: fold.flatMap((g, i) => (g === f ? [i] : [])),
  }));
}

/** Rows × columns of X (row-major). */
export function takeX(d: MatrixData, rows: number[] | null, cols: number[]): number[] {
  const p = d.nFeatures;
  const R = rows ?? Array.from({ length: nRowsOf(d) }, (_, i) => i);
  const out = new Array<number>(R.length * cols.length);
  let at = 0;
  for (const i of R) for (const j of cols) out[at++] = d.X[i * p + j]!;
  return out;
}

export interface LocalModel {
  state: unknown;
  /** Global class id of each local class id (classification), else null. */
  local: number[] | null;
}

/** Fit on rows × cols; classes re-indexed to those present (as runExperiment). */
export function fitSubset(ex: EngineExports, spec: AlgorithmSpec, params: ParamValues, d: MatrixData, rows: number[] | null, cols: number[]): LocalModel {
  const R = rows ?? Array.from({ length: nRowsOf(d) }, (_, i) => i);
  let y = R.map((i) => d.y[i]!);
  let local: number[] | null = null;
  if (isClf(d.task)) {
    local = [...new Set(y)].sort((a, b) => a - b);
    if (local.length < 2) throw new Error("A training part contains a single class.");
    const m = new Map(local.map((g, i) => [g, i]));
    y = y.map((g) => m.get(g)!);
  }
  const task = local ? (local.length <= 2 ? "binary" : "multiclass") : "regression";
  const w = d.sampleWeights && spec.supports.sampleWeight ? R.map((i) => d.sampleWeights![i]!) : undefined;
  const out = spec.fit(ex, { X: takeX(d, R, cols), nFeatures: cols.length, nRows: R.length, task, y, ...(local ? { nClasses: local.length } : {}), ...(w ? { sampleWeights: w } : {}) }, params);
  return { state: out.state, local };
}

/** Predictions in global class ids, probabilities widened to k classes. */
export function predictGlobal(ex: EngineExports, spec: AlgorithmSpec, m: LocalModel, X: number[], k: number): PredictOutput {
  const o = spec.predict(ex, m.state as never, X);
  const local = m.local;
  if (!local) return o;
  const res: PredictOutput = { predictions: o.predictions.map((i) => local[Math.trunc(i)] ?? -1) };
  if (o.proba && o.width) {
    const n = o.predictions.length;
    const proba = new Array<number>(n * k).fill(0);
    for (let i = 0; i < n; i++) for (let j = 0; j < o.width; j++) proba[i * k + local[j]!] = o.proba[i * o.width + j]!;
    res.proba = proba;
    res.width = k;
  }
  if (o.decision && local.length === k && local.every((g, i) => g === i)) res.decision = o.decision;
  return res;
}

/** sklearn scorer value (higher is better); NaN when undefined. */
export function scoreOf(ex: EngineExports, scoring: Scoring, task: MatrixTask, y: number[], o: PredictOutput, k: number): number {
  if (task === "regression") {
    const m = regressionMetrics(ex, y, o.predictions);
    const v = scoring === "auto" || scoring === "r2" ? m.r2 : scoring === "neg_mean_absolute_error" ? (m.mae == null ? null : -m.mae) : scoring === "neg_root_mean_squared_error" ? (m.rmse == null ? null : -m.rmse) : undefined;
    if (v === undefined) throw new Error(`Scoring "${scoring}" is for classification.`);
    return v ?? NaN;
  }
  const m = classificationMetrics(ex, y, o.predictions, k, o.proba, o.decision);
  const v =
    scoring === "auto" || scoring === "accuracy" ? m.accuracy : scoring === "balanced_accuracy" ? m.balanced_accuracy : scoring === "neg_log_loss" ? (m.log_loss == null ? null : -m.log_loss) : scoring === "roc_auc" ? m.roc_auc : undefined;
  if (v === undefined) throw new Error(`Scoring "${scoring}" is for regression.`);
  if (v === null && (scoring === "neg_log_loss" || scoring === "roc_auc")) throw new Error(`Scoring "${scoring}" needs probabilities or scores${scoring === "roc_auc" ? " and two classes" : ""}.`);
  return v ?? NaN;
}

/** Row permutations used by permutationImportance: one per (feature, repeat), Wasm PRNG. */
export function permutationIndices(ex: EngineExports, n: number, nFeatures: number, nRepeats: number, seed: bigint): number[][][] {
  return Array.from({ length: nFeatures }, (_, j) => Array.from({ length: nRepeats }, (_, r) => fisherYatesIndices(ex, n, seed + BigInt(j * nRepeats + r) * 7_919n, "sample")));
}

export interface PermutationImportance {
  baseline: number;
  /** nFeatures × nRepeats: baseline − permuted score. */
  importances: number[][];
  mean: number[];
  /** Population std over repeats (as sklearn). */
  std: number[];
}

/** sklearn permutation_importance on (X, y) for a fitted model, given as a predict function. */
export function permutationImportance(ex: EngineExports, predict: (X: number[]) => PredictOutput, d: MatrixData, options: { nRepeats?: number; seed?: bigint; scoring?: Scoring } = {}): PermutationImportance {
  const n = nRowsOf(d);
  const p = d.nFeatures;
  const R = options.nRepeats ?? 5;
  if (!Number.isInteger(R) || R < 1) throw new Error("nRepeats must be ≥ 1.");
  const scoring = options.scoring ?? "auto";
  const k = kOf(d);
  const baseline = scoreOf(ex, scoring, d.task, d.y, predict(d.X), k);
  const perms = permutationIndices(ex, n, p, R, options.seed ?? 0n);
  const importances = perms.map((reps, j) =>
    reps.map((perm) => {
      const Xp = d.X.slice();
      for (let i = 0; i < n; i++) Xp[i * p + j] = d.X[perm[i]! * p + j]!;
      return baseline - freeAfter(ex, () => scoreOf(ex, scoring, d.task, d.y, predict(Xp), k));
    }),
  );
  return {
    baseline,
    importances,
    mean: importances.map((v) => apiMean(ex, v)),
    std: importances.map((v) => (v.length > 1 ? Math.sqrt(variance(ex, v, 0)) : 0)),
  };
}
