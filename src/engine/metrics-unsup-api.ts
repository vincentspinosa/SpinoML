/**
 * Host wrappers for MET-06 clustering, MET-07 PCA, MET-08 anomaly metrics.
 * No JS numerical fallback.
 */

import type { EngineExports } from "./types";
import { alloc, readF64, writeF64, writeI32, readI32 } from "./memory";
import {
  MetricUndefinedError,
  MetricKernelError,
  binaryConfusion,
  precisionFromCounts,
  recallFromCounts,
  fBetaFromPR,
  rocAucBinary,
  averagePrecisionBinary,
} from "./metrics-api";

export { MetricUndefinedError, MetricKernelError };
import {
  fitPca,
  transformPca,
  inverseTransformPca,
  type PcaFitResult,
  type PcaComponentsSpec,
} from "./pca-api";

function requireOk(code: number, label: string): void {
  if (code === -20) throw new MetricUndefinedError(label);
  if (code !== 0) throw new MetricKernelError(code, label);
}

function packLabels(exports: EngineExports, labels: number[]): number {
  const ptr = alloc(exports, labels.length * 4);
  writeI32(
    exports,
    ptr,
    labels.map((v) => Math.trunc(v)),
  );
  return ptr;
}

function clusterScratchBytes(n: number, nFeat: number, kGuess: number): number {
  return (
    n * 8 +
    kGuess * nFeat * 8 +
    kGuess * 16 +
    nFeat * 8 +
    64
  ) * 8;
}

export interface ClusterInternalResult {
  value: number;
  noiseExcluded: number;
}

export function silhouette(
  exports: EngineExports,
  X: number[],
  labels: number[],
  nFeat: number,
  noiseLabel = -1,
): ClusterInternalResult {
  const n = labels.length;
  if (X.length !== n * nFeat) throw new Error("X/labels shape mismatch");
  const xPtr = alloc(exports, X.length * 8);
  writeF64(exports, xPtr, X);
  const lab = packLabels(exports, labels);
  const scratch = alloc(exports, Math.max(clusterScratchBytes(n, nFeat, n), 64));
  const out = alloc(exports, 8);
  const excl = alloc(exports, 4);
  const rc = exports.metricSilhouette(
    xPtr,
    lab,
    n,
    nFeat,
    noiseLabel,
    scratch,
    out,
    excl,
  );
  requireOk(rc, "silhouette");
  return { value: readF64(exports, out, 1)[0]!, noiseExcluded: readI32(exports, excl, 1)[0]! };
}

export function calinskiHarabasz(
  exports: EngineExports,
  X: number[],
  labels: number[],
  nFeat: number,
  noiseLabel = -1,
): ClusterInternalResult {
  const n = labels.length;
  if (X.length !== n * nFeat) throw new Error("X/labels shape mismatch");
  const xPtr = alloc(exports, X.length * 8);
  writeF64(exports, xPtr, X);
  const lab = packLabels(exports, labels);
  const scratch = alloc(exports, Math.max(clusterScratchBytes(n, nFeat, n), 64));
  const out = alloc(exports, 8);
  const excl = alloc(exports, 4);
  const rc = exports.metricCalinskiHarabasz(
    xPtr,
    lab,
    n,
    nFeat,
    noiseLabel,
    scratch,
    out,
    excl,
  );
  requireOk(rc, "calinski_harabasz");
  return { value: readF64(exports, out, 1)[0]!, noiseExcluded: readI32(exports, excl, 1)[0]! };
}

export function daviesBouldin(
  exports: EngineExports,
  X: number[],
  labels: number[],
  nFeat: number,
  noiseLabel = -1,
): ClusterInternalResult {
  const n = labels.length;
  if (X.length !== n * nFeat) throw new Error("X/labels shape mismatch");
  const xPtr = alloc(exports, X.length * 8);
  writeF64(exports, xPtr, X);
  const lab = packLabels(exports, labels);
  const scratch = alloc(exports, Math.max(clusterScratchBytes(n, nFeat, n), 64));
  const out = alloc(exports, 8);
  const excl = alloc(exports, 4);
  const rc = exports.metricDaviesBouldin(
    xPtr,
    lab,
    n,
    nFeat,
    noiseLabel,
    scratch,
    out,
    excl,
  );
  requireOk(rc, "davies_bouldin");
  return { value: readF64(exports, out, 1)[0]!, noiseExcluded: readI32(exports, excl, 1)[0]! };
}

function externalCall(
  exports: EngineExports,
  labelsTrue: number[],
  labelsPred: number[],
  fn: (
    t: number,
    p: number,
    n: number,
    scratch: number,
    out: number,
  ) => number,
  label: string,
): number {
  if (labelsTrue.length !== labelsPred.length) throw new Error("length mismatch");
  const n = labelsTrue.length;
  const t = packLabels(exports, labelsTrue);
  const p = packLabels(exports, labelsPred);
  const scratch = alloc(exports, (n * n + 6 * n + 8) * 4);
  const out = alloc(exports, 8);
  const rc = fn(t, p, n, scratch, out);
  requireOk(rc, label);
  return readF64(exports, out, 1)[0]!;
}

export function adjustedRandIndex(
  exports: EngineExports,
  labelsTrue: number[],
  labelsPred: number[],
): number {
  return externalCall(
    exports,
    labelsTrue,
    labelsPred,
    exports.metricAdjustedRand.bind(exports),
    "adjusted_rand",
  );
}

export function nmiArithmetic(
  exports: EngineExports,
  labelsTrue: number[],
  labelsPred: number[],
): number {
  return externalCall(
    exports,
    labelsTrue,
    labelsPred,
    exports.metricNmiArithmetic.bind(exports),
    "nmi",
  );
}

export function homogeneity(
  exports: EngineExports,
  labelsTrue: number[],
  labelsPred: number[],
): number {
  if (labelsTrue.length !== labelsPred.length) throw new Error("length mismatch");
  const n = labelsTrue.length;
  const t = packLabels(exports, labelsTrue);
  const p = packLabels(exports, labelsPred);
  const scratch = alloc(exports, (n * n + 6 * n + 8) * 4);
  const out = alloc(exports, 8);
  requireOk(
    exports.metricHomogeneityCompletenessV(t, p, n, 0, scratch, out),
    "homogeneity",
  );
  return readF64(exports, out, 1)[0]!;
}

export function completeness(
  exports: EngineExports,
  labelsTrue: number[],
  labelsPred: number[],
): number {
  if (labelsTrue.length !== labelsPred.length) throw new Error("length mismatch");
  const n = labelsTrue.length;
  const t = packLabels(exports, labelsTrue);
  const p = packLabels(exports, labelsPred);
  const scratch = alloc(exports, (n * n + 6 * n + 8) * 4);
  const out = alloc(exports, 8);
  requireOk(
    exports.metricHomogeneityCompletenessV(t, p, n, 1, scratch, out),
    "completeness",
  );
  return readF64(exports, out, 1)[0]!;
}

export function vMeasure(
  exports: EngineExports,
  labelsTrue: number[],
  labelsPred: number[],
): number {
  if (labelsTrue.length !== labelsPred.length) throw new Error("length mismatch");
  const n = labelsTrue.length;
  const t = packLabels(exports, labelsTrue);
  const p = packLabels(exports, labelsPred);
  const scratch = alloc(exports, (n * n + 6 * n + 8) * 4);
  const out = alloc(exports, 8);
  requireOk(
    exports.metricHomogeneityCompletenessV(t, p, n, 2, scratch, out),
    "v_measure",
  );
  return readF64(exports, out, 1)[0]!;
}

export function fowlkesMallows(
  exports: EngineExports,
  labelsTrue: number[],
  labelsPred: number[],
): number {
  return externalCall(
    exports,
    labelsTrue,
    labelsPred,
    exports.metricFowlkesMallows.bind(exports),
    "fowlkes_mallows",
  );
}

/** MET-07 PCA metrics panel. */
export interface PcaMetricsResult {
  explainedVariance: number[];
  explainedVarianceRatio: number[];
  cumulativeExplainedVariance: number[];
  reconstructionMse: number;
  trustworthiness: number | null;
  fit: PcaFitResult;
}

export const FACTORY_TRUSTWORTHINESS_K = 5;

export function pcaMetrics(
  exports: EngineExports,
  X: number[],
  nFeat: number,
  components: PcaComponentsSpec = { mode: "all" },
  options: {
    whiten?: boolean;
    trustworthinessK?: number | null;
    /**
     * Already-fitted model: metrics are computed at ITS kept k (reconstruction
     * MSE through k components). Without it the model is fitted from
     * `components` — with { mode: "all" } the reconstruction MSE is ≈ 0.
     */
    fit?: PcaFitResult;
  } = {},
): PcaMetricsResult {
  const m = X.length / nFeat;
  if (!Number.isInteger(m)) throw new Error("X shape");
  if (options.fit && options.fit.nFeatures !== nFeat) {
    throw new Error("pcaMetrics: fitted model feature count mismatch");
  }
  const fit = options.fit ?? fitPca(exports, X, nFeat, components);
  const scores = transformPca(exports, X, fit, options.whiten ?? false);
  const recon = inverseTransformPca(exports, scores, fit, options.whiten ?? false);

  // Centered original for reconstruction comparison (MET-07)
  const centered = new Array<number>(X.length);
  for (let i = 0; i < m; i++) {
    for (let d = 0; d < nFeat; d++) {
      centered[i * nFeat + d] = X[i * nFeat + d]! - fit.mean[d]!;
    }
  }
  const reconCentered = new Array<number>(recon.length);
  for (let i = 0; i < m; i++) {
    for (let d = 0; d < nFeat; d++) {
      reconCentered[i * nFeat + d] = recon[i * nFeat + d]! - fit.mean[d]!;
    }
  }

  const oPtr = alloc(exports, centered.length * 8);
  const rPtr = alloc(exports, reconCentered.length * 8);
  writeF64(exports, oPtr, centered);
  writeF64(exports, rPtr, reconCentered);
  const outMse = alloc(exports, 8);
  requireOk(
    exports.metricReconstructionMse(oPtr, rPtr, m, nFeat, outMse),
    "reconstruction_mse",
  );

  const ratioPtr = alloc(exports, fit.explainedVarianceRatio.length * 8);
  writeF64(exports, ratioPtr, fit.explainedVarianceRatio);
  const cumPtr = alloc(exports, fit.explainedVarianceRatio.length * 8);
  requireOk(
    exports.metricCumulativeExplainedVariance(
      ratioPtr,
      fit.nComponents,
      cumPtr,
    ),
    "cumulative_ev",
  );

  let trustworthiness: number | null = null;
  const kOpt = options.trustworthinessK;
  if (kOpt != null && kOpt > 0) {
    const xPtr = alloc(exports, X.length * 8);
    const yPtr = alloc(exports, scores.length * 8);
    writeF64(exports, xPtr, X);
    writeF64(exports, yPtr, scores);
    const scratch = alloc(exports, (2 * m * m + 4) * 8);
    const outT = alloc(exports, 8);
    requireOk(
      exports.metricTrustworthiness(
        xPtr,
        yPtr,
        m,
        nFeat,
        fit.nComponents,
        kOpt,
        scratch,
        outT,
      ),
      "trustworthiness",
    );
    trustworthiness = readF64(exports, outT, 1)[0]!;
  }

  return {
    explainedVariance: fit.explainedVariance,
    explainedVarianceRatio: fit.explainedVarianceRatio,
    cumulativeExplainedVariance: Array.from(
      readF64(exports, cumPtr, fit.nComponents),
    ),
    reconstructionMse: readF64(exports, outMse, 1)[0]!,
    trustworthiness,
    fit,
  };
}

/**
 * MET-08 anomaly metrics. Positive class = outlier (1).
 * Scores: higher = more abnormal. Without labels, only counts.
 */
export interface AnomalyMetricsResult {
  hasLabels: boolean;
  nInlier: number;
  nOutlierPred: number;
  threshold: number | null;
  scoreDirection: "higher_more_abnormal";
  precision: number | null;
  recall: number | null;
  f1: number | null;
  rocAuc: number | null;
  averagePrecision: number | null;
  confusion: { tn: number; fp: number; fn: number; tp: number } | null;
}

export function anomalyMetrics(
  exports: EngineExports,
  scores: number[],
  options: {
    /** Ground-truth: 1 = outlier, 0 = inlier. */
    labels?: number[];
    /** Decision threshold on scores; default mid-range diagnostic only. */
    threshold?: number;
    predictions?: number[];
  } = {},
): AnomalyMetricsResult {
  const n = scores.length;
  const thr = options.threshold ?? null;
  const preds =
    options.predictions ??
    (thr == null ? scores.map(() => 0) : scores.map((s) => (s > thr ? 1 : 0)));
  let nOutlierPred = 0;
  for (const p of preds) if (p === 1) nOutlierPred++;

  if (!options.labels) {
    return {
      hasLabels: false,
      nInlier: n - nOutlierPred,
      nOutlierPred,
      threshold: thr,
      scoreDirection: "higher_more_abnormal",
      precision: null,
      recall: null,
      f1: null,
      rocAuc: null,
      averagePrecision: null,
      confusion: null,
    };
  }
  if (options.labels.length !== n) throw new Error("labels length mismatch");
  const y = options.labels.map((v) => (v === 1 ? 1 : 0));
  const pred = preds.map((v) => (v === 1 ? 1 : 0));
  const conf = binaryConfusion(exports, y, pred);
  const precision = precisionFromCounts(exports, conf.tp, conf.fp);
  const recall = recallFromCounts(exports, conf.tp, conf.fn);
  const f1 = fBetaFromPR(exports, precision, recall, 1);
  const rocAuc = rocAucBinary(exports, y, scores);
  const averagePrecision = averagePrecisionBinary(exports, y, scores);
  return {
    hasLabels: true,
    nInlier: y.filter((v) => v === 0).length,
    nOutlierPred,
    threshold: options.threshold ?? thr,
    scoreDirection: "higher_more_abnormal",
    precision,
    recall,
    f1,
    rocAuc,
    averagePrecision,
    confusion: conf,
  };
}
