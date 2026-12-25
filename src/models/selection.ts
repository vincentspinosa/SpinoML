/**
 * Model-based feature selection and permutation importance on a numeric matrix (engines plan
 * 6.5), built on the algorithm registry: RFE / RFECV, sequential selection, SelectFromModel and
 * permutation importance, following scikit-learn 1.6's algorithms step for step. Scores and
 * reductions come from Wasm kernels; folds are index bookkeeping.
 */
import type { EngineExports } from "../engine/types";
import { variance } from "../engine/api";
import { classificationMetrics, regressionMetrics } from "../evaluation/basic-metrics";
import { apiMean, apiMedian, apiSum } from "../preprocessing/ops/agg-wasm";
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
export const SCORINGS: readonly Scoring[] = ["auto", "r2", "neg_mean_absolute_error", "neg_root_mean_squared_error", "accuracy", "balanced_accuracy", "neg_log_loss", "roc_auc"];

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
    const cls = o.classes ?? Array.from({ length: o.width }, (_, j) => j);
    const proba = new Array<number>(n * k).fill(0);
    for (let i = 0; i < n; i++) for (let j = 0; j < o.width; j++) proba[i * k + local[cls[j]!]!] = o.proba[i * o.width + j]!;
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

/** Per-fold scores of the model trained on the fold's training rows, columns `cols`. */
export function crossValScores(ex: EngineExports, spec: AlgorithmSpec, params: ParamValues, d: MatrixData, folds: Fold[], scoring: Scoring, cols?: number[]): number[] {
  const C = cols ?? Array.from({ length: d.nFeatures }, (_, j) => j);
  const k = kOf(d);
  return folds.map((f) => {
    const m = fitSubset(ex, spec, params, d, f.train, C);
    return scoreOf(ex, scoring, d.task, f.test.map((i) => d.y[i]!), predictGlobal(ex, spec, m, takeX(d, f.test, C), k), k);
  });
}

/**
 * Per-feature importance from the fitted model (sklearn _get_feature_importances):
 * tree importances or coefficients; "square": squares summed over classes (RFE),
 * "norm1": absolute values summed over classes (SelectFromModel).
 */
export function modelImportances(ex: EngineExports, spec: AlgorithmSpec, state: unknown, nFeatures: number, transform: "square" | "norm1"): number[] {
  const names = Array.from({ length: nFeatures }, (_, j) => `f${j}`);
  const info = spec.introspect?.(ex, state as never, names) ?? {};
  const t = (v: number) => (transform === "square" ? v * v : Math.abs(v));
  const fromRows = (rows: number[][]) => (rows.length === 1 ? rows[0]!.map(t) : names.map((_, j) => apiSum(ex, rows.map((r) => t(r[j]!)))));
  const imp = info.importances as Record<string, number> | null | undefined;
  if (imp && typeof imp === "object" && !Array.isArray(imp)) return names.map((n) => t(Number(imp[n])));
  const coef = info.coefficients as unknown;
  if (coef && typeof coef === "object") {
    if (Array.isArray(coef)) {
      if (coef.length && typeof coef[0] === "object") return fromRows((coef as Record<string, number>[]).map((r) => names.map((n) => Number(r[n]))));
      const flat = coef as number[];
      if (flat.length % nFeatures === 0 && flat.length > 0) return fromRows(Array.from({ length: flat.length / nFeatures }, (_, c) => flat.slice(c * nFeatures, (c + 1) * nFeatures)));
    } else return names.map((n) => t(Number((coef as Record<string, number>)[n])));
  }
  throw new Error(`${spec.label} exposes neither coefficients nor feature importances: use sequential selection or permutation importance.`);
}

const stepCount = (step: number, nFeatures: number) => {
  if (!(step > 0)) throw new Error("step must be > 0.");
  return step < 1 ? Math.max(1, Math.floor(step * nFeatures)) : Math.floor(step);
};

interface RfePath {
  support: boolean[];
  ranking: number[];
  model: LocalModel;
  stepNFeatures: number[];
  stepScores: number[];
}

/** sklearn RFE._fit: drop the `step` least important features until nSelect remain. */
function rfePath(ex: EngineExports, spec: AlgorithmSpec, params: ParamValues, d: MatrixData, rows: number[] | null, nSelect: number, step: number, stepScore?: (m: LocalModel, cols: number[]) => number): RfePath {
  const p = d.nFeatures;
  const support = new Array<boolean>(p).fill(true);
  const ranking = new Array<number>(p).fill(1);
  const stepNFeatures: number[] = [];
  const stepScores: number[] = [];
  const count = () => support.filter(Boolean).length;
  while (count() > nSelect) {
    const features = support.flatMap((s, j) => (s ? [j] : []));
    const m = fitSubset(ex, spec, params, d, rows, features);
    const imp = modelImportances(ex, spec, m.state, features.length, "square");
    const ranks = features.map((_, i) => i).sort((a, b) => imp[a]! - imp[b]! || a - b);
    const threshold = Math.min(step, count() - nSelect);
    if (stepScore) {
      stepNFeatures.push(features.length);
      stepScores.push(stepScore(m, features));
    }
    for (const r of ranks.slice(0, threshold)) support[features[r]!] = false;
    for (let j = 0; j < p; j++) if (!support[j]) ranking[j]!++;
  }
  const features = support.flatMap((s, j) => (s ? [j] : []));
  const model = fitSubset(ex, spec, params, d, rows, features);
  if (stepScore) {
    stepNFeatures.push(features.length);
    stepScores.push(stepScore(model, features));
  }
  return { support, ranking, model, stepNFeatures, stepScores };
}

/** Number of features to keep: integer, or a fraction of nFeatures (sklearn); default half. */
function resolveCount(v: number | null | undefined, p: number): number {
  if (v == null) return Math.floor(p / 2);
  if (v > 0 && v < 1) return Math.floor(p * v);
  if (!Number.isInteger(v) || v < 1) throw new Error("The number of features must be a positive integer or a fraction in (0, 1).");
  return Math.min(v, p);
}

export interface RfeResult {
  support: boolean[];
  /** 1 = selected; larger = eliminated earlier. */
  ranking: number[];
  nFeatures: number;
  model: LocalModel;
}

export function rfe(ex: EngineExports, spec: AlgorithmSpec, params: ParamValues, d: MatrixData, options: { nFeaturesToSelect?: number | null; step?: number } = {}): RfeResult {
  const n = resolveCount(options.nFeaturesToSelect, d.nFeatures);
  const r = rfePath(ex, spec, params, d, null, Math.max(1, n), stepCount(options.step ?? 1, d.nFeatures));
  return { support: r.support, ranking: r.ranking, nFeatures: r.support.filter(Boolean).length, model: r.model };
}

export interface RfecvResult extends RfeResult {
  cvResults: { nFeatures: number[]; meanTestScore: number[]; stdTestScore: number[]; splitTestScores: number[][] };
}

/** sklearn RFECV: RFE path per fold, scores summed per feature count, fewest features on ties. */
export function rfecv(ex: EngineExports, spec: AlgorithmSpec, params: ParamValues, d: MatrixData, options: { step?: number; minFeaturesToSelect?: number; folds?: Fold[]; nFolds?: number; scoring?: Scoring } = {}): RfecvResult {
  const step = stepCount(options.step ?? 1, d.nFeatures);
  const minF = Math.max(1, options.minFeaturesToSelect ?? 1);
  const folds = options.folds ?? matrixFolds(ex, d.y, d.task, options.nFolds ?? 5);
  const scoring = options.scoring ?? "auto";
  const k = kOf(d);
  const perFold = folds.map((f) => {
    const yTest = f.test.map((i) => d.y[i]!);
    const path = rfePath(ex, spec, params, d, f.train, minF, step, (m, cols) => scoreOf(ex, scoring, d.task, yTest, predictGlobal(ex, spec, m, takeX(d, f.test, cols), k), k));
    return path;
  });
  const nRev = [...perFold[0]!.stepNFeatures].reverse();
  const scoresRev = perFold.map((f) => [...f.stepScores].reverse());
  const sums = nRev.map((_, t) => apiSum(ex, scoresRev.map((s) => s[t]!)));
  let best = 0;
  for (let t = 1; t < sums.length; t++) if (sums[t]! > sums[best]!) best = t;
  const nBest = nRev[best]!;
  const final = rfePath(ex, spec, params, d, null, nBest, step);
  return {
    support: final.support,
    ranking: final.ranking,
    nFeatures: nBest,
    model: final.model,
    cvResults: {
      nFeatures: nRev,
      meanTestScore: nRev.map((_, t) => apiMean(ex, scoresRev.map((s) => s[t]!))),
      stdTestScore: nRev.map((_, t) => Math.sqrt(variance(ex, scoresRev.map((s) => s[t]!), 0))),
      splitTestScores: scoresRev,
    },
  };
}

export interface SequentialResult {
  support: boolean[];
  /** Feature added (forward) or removed (backward) at each iteration, with the CV score after it. */
  history: Array<{ feature: number; score: number }>;
}

/** sklearn SequentialFeatureSelector (greedy, CV mean score; ties → lowest index). */
export function sequentialSelect(ex: EngineExports, spec: AlgorithmSpec, params: ParamValues, d: MatrixData, options: { direction?: "forward" | "backward"; nFeaturesToSelect?: number | "auto"; tol?: number | null; folds?: Fold[]; nFolds?: number; scoring?: Scoring } = {}): SequentialResult {
  const p = d.nFeatures;
  const direction = options.direction ?? "forward";
  const tol = options.tol ?? null;
  const auto = (options.nFeaturesToSelect ?? "auto") === "auto";
  if (tol !== null && tol < 0 && direction === "forward") throw new Error("tol must be ≥ 0 for forward selection.");
  let nSelect: number;
  if (auto) nSelect = tol !== null ? p - 1 : Math.floor(p / 2);
  else {
    const v = options.nFeaturesToSelect as number;
    nSelect = v > 0 && v < 1 ? Math.floor(p * v) : v;
    if (!Number.isInteger(nSelect) || nSelect < 1 || nSelect >= p) throw new Error("nFeaturesToSelect must be between 1 and the number of features − 1.");
  }
  const folds = options.folds ?? matrixFolds(ex, d.y, d.task, options.nFolds ?? 5);
  const scoring = options.scoring ?? "auto";
  const mask = new Array<boolean>(p).fill(false);
  // As sklearn: in automatic mode the loop runs up to p − 1 rounds in BOTH directions (the tol test stops it);
  // p − nSelect would allow a single removal in automatic backward mode.
  const nIter = auto || direction === "forward" ? nSelect : p - nSelect;
  let oldScore = -Infinity;
  const history: SequentialResult["history"] = [];
  for (let it = 0; it < nIter; it++) {
    let bestJ = -1;
    let bestS = -Infinity;
    for (let j = 0; j < p; j++) {
      if (mask[j]) continue;
      const cand = mask.slice();
      cand[j] = true;
      const cols = cand.flatMap((c, q) => ((direction === "forward" ? c : !c) ? [q] : []));
      const s = apiMean(ex, crossValScores(ex, spec, params, d, folds, scoring, cols));
      if (bestJ < 0 || s > bestS) {
        bestJ = j;
        bestS = s;
      }
    }
    if (auto && tol !== null && bestS - oldScore < tol) break;
    oldScore = bestS;
    mask[bestJ] = true;
    history.push({ feature: bestJ, score: bestS });
  }
  return { support: direction === "forward" ? mask : mask.map((m) => !m), history };
}

export interface SelectFromModelResult {
  support: boolean[];
  importances: number[];
  threshold: number;
  model: LocalModel;
}

/**
 * sklearn SelectFromModel: keep features with importance ≥ threshold ("mean", "median",
 * "<scale>*mean|median", a number, or "auto" = 1e-5 for L1-penalised models else mean),
 * optionally the maxFeatures largest.
 */
export function selectFromModel(ex: EngineExports, spec: AlgorithmSpec, params: ParamValues, d: MatrixData, options: { threshold?: string | number; maxFeatures?: number | null } = {}): SelectFromModelResult {
  const all = Array.from({ length: d.nFeatures }, (_, j) => j);
  const model = fitSubset(ex, spec, params, d, null, all);
  const imp = modelImportances(ex, spec, model.state, d.nFeatures, "norm1");
  let th = options.threshold ?? "auto";
  if (th === "auto") {
    const l1 = spec.id === "lasso" || params.penalty === "l1" || (spec.id === "elastic_net" && params.l1Ratio === 1);
    th = l1 ? 1e-5 : "mean";
  }
  let threshold: number;
  if (typeof th === "number") threshold = th;
  else {
    const m = /^\s*(?:([0-9.eE+-]+)\s*\*\s*)?(mean|median)\s*$/.exec(th);
    if (!m) {
      const v = Number(th);
      if (!Number.isFinite(v)) throw new Error(`Unknown threshold "${th}": use mean, median, 1.5*mean or a number.`);
      threshold = v;
    } else {
      const base = m[2] === "mean" ? apiMean(ex, imp) : apiMedian(ex, imp);
      threshold = m[1] ? Number(m[1]) * base : base;
    }
  }
  let support = imp.map((v) => v >= threshold);
  if (options.maxFeatures != null) {
    const order = all.slice().sort((a, b) => imp[b]! - imp[a]! || a - b);
    const top = new Set(order.slice(0, options.maxFeatures));
    support = all.map((j) => top.has(j) && imp[j]! >= threshold);
  }
  return { support, importances: imp, threshold, model };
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
      return baseline - scoreOf(ex, scoring, d.task, d.y, predict(Xp), k);
    }),
  );
  return {
    baseline,
    importances,
    mean: importances.map((v) => apiMean(ex, v)),
    std: importances.map((v) => (v.length > 1 ? Math.sqrt(variance(ex, v, 0)) : 0)),
  };
}
