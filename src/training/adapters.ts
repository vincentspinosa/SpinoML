/**
 * Compatibility layer for the current Train / Experiments / Search pages:
 * maps their option object onto algorithm-registry parameters and calls the
 * registry specs. No per-algorithm switch remains here (engines plan 6.1).
 */
import type { EngineExports } from "../engine/types";
import type { KernelName } from "../engine/kernel-svm-api";
import type { MlpTask } from "../engine/mlp-api";
import type { ParamValues } from "../core/params";
import "../models/specs";
import { algorithmForStateKind, getAlgorithm, resolveAlgorithmParams, type AlgorithmSpec, type ResolvedTask } from "../models/registry";
import { uniqueSortedLabels } from "./matrix";

export interface FitPredictBundle {
  algorithmId: string;
  /** Opaque JSON-serializable state for .spinoml */
  state: Record<string, unknown>;
  predict(exports: EngineExports, X: number[]): number[];
  /** regression | classification | unsupervised */
  metricKind: "regression" | "classification" | "unsupervised";
}

export type SvmKernelOption = KernelName;

export interface AdapterOptions {
  alpha?: number;
  l1Ratio?: number;
  fitIntercept?: boolean;
  selection?: "cyclic" | "random";
  positive?: boolean;
  C?: number;
  /** SVC/SVR kernel: "linear" selects LIBLINEAR (historical behaviour), others SMO. */
  kernel?: SvmKernelOption;
  gamma?: number | "scale" | "auto";
  degree?: number;
  coef0?: number;
  epsilon?: number;
  shrinking?: boolean;
  tol?: number;
  maxIter?: number;
  probability?: boolean;
  svmRandomSeed?: number;
  classWeight?: Record<number, number> | "balanced";
  sampleWeights?: number[];
  mlpTask?: MlpTask;
  hiddenLayers?: number[];
  epochs?: number;
  learningRate?: number;
  batchSize?: number;
  seed?: bigint;
  nClusters?: number;
  nComponents?: number;
  dropout?: number;
  earlyStopping?: boolean;
  patience?: number;
  validationFraction?: number;
}

/** Page options → registry parameters of `spec` (only the names the spec declares). */
export function paramsFromAdapterOptions(spec: AlgorithmSpec, o: AdapterOptions, nRows: number): ParamValues {
  const p: ParamValues = {};
  const set = (k: string, v: unknown) => {
    if (v !== undefined) p[k] = v;
  };
  set("alpha", o.alpha);
  set("l1Ratio", o.l1Ratio);
  set("fitIntercept", o.fitIntercept);
  set("selection", o.selection);
  set("positive", o.positive);
  set("C", o.C);
  if (spec.id === "svc" || spec.id === "svr") {
    const k = o.kernel ?? "rbf";
    set("solver", k === "linear" ? "liblinear" : "smo");
    if (k !== "linear") set("kernel", k);
    if (typeof o.gamma === "number") {
      set("gamma", "value");
      set("gammaValue", o.gamma);
    } else set("gamma", o.gamma);
    if (o.maxIter !== undefined) set("maxIter", o.maxIter > 0 ? o.maxIter : null);
    if (spec.id === "svc" && o.classWeight === "balanced") set("classWeight", "balanced");
    if (spec.id === "svc") set("probability", o.probability);
    set("plattSeed", o.svmRandomSeed);
  } else set("maxIter", o.maxIter);
  set("degree", o.degree);
  set("coef0", o.coef0);
  set("epsilon", o.epsilon);
  set("shrinking", o.shrinking);
  set("tol", o.tol);
  set("hiddenLayers", o.hiddenLayers);
  set("epochs", o.epochs);
  set("learningRate", o.learningRate);
  set("batchSize", o.batchSize);
  set("dropout", o.dropout);
  set("earlyStopping", o.earlyStopping);
  set("patience", o.patience);
  if (o.validationFraction !== undefined && o.validationFraction > 0) set("validationFraction", o.validationFraction);
  if (o.seed !== undefined) set("seed", o.seed.toString());
  if (spec.id === "kmeans" || spec.id === "agglomerative") set("nClusters", o.nClusters !== undefined ? Math.min(o.nClusters, nRows) : undefined);
  if (spec.id === "gaussian_mixture") set("nComponents", Math.min(o.nComponents ?? 2, Math.max(1, nRows)));
  const names = new Set(spec.params.map((s) => s.name));
  for (const k of Object.keys(p)) if (!names.has(k)) delete p[k];
  return resolveAlgorithmParams(spec, p);
}

function metricKindOf(spec: AlgorithmSpec, task: ResolvedTask): FitPredictBundle["metricKind"] {
  if (task === "regression") return "regression";
  if (task === "binary" || task === "multiclass") return "classification";
  return "unsupervised";
  void spec;
}

const mapLabels = (pred: number[], labels: number[] | undefined) => (labels ? pred.map((i) => labels[Math.trunc(i)] ?? i) : pred);

export function fitAdapter(
  exports: EngineExports,
  algorithmId: string,
  X: number[],
  y: number[] | null,
  nFeatures: number,
  options: AdapterOptions = {},
): FitPredictBundle {
  const spec = getAlgorithm(algorithmId);
  if (spec.needsTarget && (!y || y.length === 0)) throw new Error(`${algorithmId} requires a target column`);
  const nRows = X.length / nFeatures;
  let task: ResolvedTask;
  if (spec.id === "mlp") task = options.mlpTask ?? "regression";
  else if (spec.family === "classification") task = "binary";
  else task = spec.family === "regression" ? "regression" : spec.family === "clustering" ? "clustering" : spec.family === "anomaly" ? "anomaly" : "decomposition";
  let yFit = y ?? undefined;
  let labels: number[] | undefined;
  let nClasses: number | undefined;
  if (task === "binary" || task === "multiclass") {
    labels = uniqueSortedLabels(y!);
    const map = new Map(labels.map((c, i) => [c, i]));
    yFit = y!.map((v) => map.get(Math.trunc(v))!);
    nClasses = labels.length;
    if (spec.id !== "mlp") task = nClasses <= 2 ? "binary" : "multiclass";
  }
  const params = paramsFromAdapterOptions(spec, options, nRows);
  const classWeightMap = typeof options.classWeight === "object" && labels ? Object.fromEntries(Object.entries(options.classWeight).map(([k, w]) => [labels!.indexOf(Number(k)), w])) : undefined;
  const out = spec.fit(
    exports,
    {
      X,
      nFeatures,
      nRows,
      task,
      ...(yFit ? { y: yFit } : {}),
      ...(nClasses !== undefined ? { nClasses } : {}),
      ...(options.sampleWeights && spec.supports.sampleWeight ? { sampleWeights: options.sampleWeights } : {}),
      ...(classWeightMap ? { classWeightMap } : {}),
    },
    params,
  );
  const state = { ...(out.state as Record<string, unknown>), ...(labels ? { labels } : {}) };
  return {
    algorithmId,
    metricKind: metricKindOf(spec, task),
    state,
    predict: (ex, Xq) => predictFromSavedState(ex, algorithmId, state, Xq),
  };
}

function specFor(algorithmId: string, state: Record<string, unknown>): AlgorithmSpec {
  return algorithmForStateKind(String(state.kind ?? "")) ?? getAlgorithm(algorithmId);
}

/** Predictions from a saved state (never refits, F-25). Classifier ids map back through state.labels. */
export function predictFromSavedState(exports: EngineExports, algorithmId: string, state: Record<string, unknown>, X: number[]): number[] {
  const spec = specFor(algorithmId, state);
  if (!spec.supports.predictsNewData) {
    const labels = state.labels as number[];
    if (X.length / (state.nFeatures as number) === state.nTrain) return labels.map(Number);
    throw new Error(`${spec.label} has no prediction for new rows (as in scikit-learn).`);
  }
  const out = spec.predict(exports, state as never, X);
  // Isolation Forest: the pages show sklearn score_samples (higher = more normal).
  if (spec.family === "anomaly" && out.scores) return out.scores.map((v) => -v);
  return mapLabels(out.predictions, state.labels as number[] | undefined);
}

export { specFor as algorithmSpecForState };
