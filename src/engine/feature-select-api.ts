/**
 * Host wrappers for Wasm feature selection (P-30).
 * No JS numerical fallback. Fit statistics use the rows the caller supplies
 * (training rows only in predictive pipelines — F-52).
 */

import type { EngineExports } from "./types";
import { alloc, readF64, writeF64 } from "./memory";
import { fitLinearSvd } from "./linear-api";

export class FeatureSelectError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(`Wasm feature-select ${label} failed with code ${code}`);
    this.name = "FeatureSelectError";
  }
}

export const FACTORY_FEATURE_SELECT = {
  varianceThreshold: 0.0,
  corrThreshold: 0.95,
  selectK: 10,
  selectPercentile: 10.0,
  rfeStep: 1,
  miBins: 10,
  /** Reserved for future kNN MI; discrete/binned MI is deterministic. */
  miSeed: 0n,
} as const;

function packValid(exports: EngineExports, valid: boolean[]): number {
  const ptr = alloc(exports, valid.length);
  const view = new Uint8Array(exports.memory.buffer, ptr, valid.length);
  for (let i = 0; i < valid.length; i++) view[i] = valid[i] ? 1 : 0;
  return ptr;
}

function readKeep(exports: EngineExports, ptr: number, n: number): boolean[] {
  const view = new Uint8Array(exports.memory.buffer, ptr, n);
  return Array.from(view, (v) => v !== 0);
}

function requireOk(code: number, label: string): void {
  if (code !== 0) throw new FeatureSelectError(code, label);
}

function packMatrix(
  exports: EngineExports,
  X: number[],
  valid: boolean[],
  nRows: number,
  nCols: number,
): { xPtr: number; vPtr: number } {
  if (X.length !== nRows * nCols || valid.length !== nRows * nCols) {
    throw new Error("X/valid shape mismatch");
  }
  const xPtr = alloc(exports, X.length * 8);
  writeF64(exports, xPtr, X);
  const vPtr = packValid(exports, valid);
  return { xPtr, vPtr };
}

export function varianceThreshold(
  exports: EngineExports,
  X: number[],
  valid: boolean[],
  nRows: number,
  nCols: number,
  threshold: number = FACTORY_FEATURE_SELECT.varianceThreshold,
): { keep: boolean[]; variances: number[] } {
  const { xPtr, vPtr } = packMatrix(exports, X, valid, nRows, nCols);
  const colScratch = alloc(exports, Math.max(nRows, 1) * 8);
  const validScratch = alloc(exports, Math.max(nRows, 1));
  const outVar = alloc(exports, 8);
  const outKeep = alloc(exports, nCols);
  const variances: number[] = [];
  // Per-column variance via Wasm; then keep mask in one pass
  requireOk(
    exports.featureVarianceThreshold(
      xPtr,
      vPtr,
      nRows,
      nCols,
      threshold,
      colScratch,
      validScratch,
      outVar,
      outKeep,
    ),
    "varianceThreshold",
  );
  // Recompute variances for diagnostics (same Wasm kernel)
  for (let j = 0; j < nCols; j++) {
    const col: number[] = [];
    const colValid: boolean[] = [];
    for (let i = 0; i < nRows; i++) {
      col.push(X[i * nCols + j]!);
      colValid.push(valid[i * nCols + j]!);
    }
    const cPtr = alloc(exports, Math.max(nRows, 1) * 8);
    writeF64(exports, cPtr, col);
    const mPtr = packValid(exports, colValid);
    const ov = alloc(exports, 8);
    const rc = exports.featureColVariance(cPtr, mPtr, nRows, ov);
    variances.push(rc === 0 ? readF64(exports, ov, 1)[0]! : 0);
  }
  return { keep: readKeep(exports, outKeep, nCols), variances };
}

export function correlationFilter(
  exports: EngineExports,
  X: number[],
  valid: boolean[],
  nRows: number,
  nCols: number,
  threshold: number = FACTORY_FEATURE_SELECT.corrThreshold,
): boolean[] {
  const { xPtr, vPtr } = packMatrix(exports, X, valid, nRows, nCols);
  const colA = alloc(exports, Math.max(nRows, 1) * 8);
  const colB = alloc(exports, Math.max(nRows, 1) * 8);
  const validA = alloc(exports, Math.max(nRows, 1));
  const validB = alloc(exports, Math.max(nRows, 1));
  const outR = alloc(exports, 8);
  const outKeep = alloc(exports, nCols);
  requireOk(
    exports.featureCorrFilter(
      xPtr,
      vPtr,
      nRows,
      nCols,
      threshold,
      colA,
      colB,
      validA,
      validB,
      outR,
      outKeep,
    ),
    "corrFilter",
  );
  return readKeep(exports, outKeep, nCols);
}

export function fRegressionScores(
  exports: EngineExports,
  X: number[],
  validX: boolean[],
  y: number[],
  validY: boolean[],
  nRows: number,
  nCols: number,
): number[] {
  const { xPtr, vPtr } = packMatrix(exports, X, validX, nRows, nCols);
  const yPtr = alloc(exports, nRows * 8);
  writeF64(exports, yPtr, y);
  const yMask = packValid(exports, validY);
  const colScratch = alloc(exports, Math.max(nRows, 1) * 8);
  const validScratch = alloc(exports, Math.max(nRows, 1));
  const outR = alloc(exports, 8);
  const outScores = alloc(exports, nCols * 8);
  requireOk(
    exports.featureFRegression(
      xPtr,
      vPtr,
      yPtr,
      yMask,
      nRows,
      nCols,
      colScratch,
      validScratch,
      outR,
      outScores,
    ),
    "fRegression",
  );
  return Array.from(readF64(exports, outScores, nCols));
}

export function fClassifScores(
  exports: EngineExports,
  X: number[],
  validX: boolean[],
  y: number[],
  validY: boolean[],
  nRows: number,
  nCols: number,
  nClasses: number,
): number[] {
  const { xPtr, vPtr } = packMatrix(exports, X, validX, nRows, nCols);
  const yPtr = alloc(exports, nRows * 8);
  writeF64(exports, yPtr, y);
  const yMask = packValid(exports, validY);
  const colScratch = alloc(exports, Math.max(nRows, 1) * 8);
  const classSums = alloc(exports, nClasses * 8);
  const classCounts = alloc(exports, nClasses * 4);
  const outScores = alloc(exports, nCols * 8);
  requireOk(
    exports.featureFClassif(
      xPtr,
      vPtr,
      yPtr,
      yMask,
      nRows,
      nCols,
      nClasses,
      colScratch,
      classSums,
      classCounts,
      outScores,
    ),
    "fClassif",
  );
  return Array.from(readF64(exports, outScores, nCols));
}

/**
 * Equal-frequency bin ids for one column (train quantiles type-7).
 * Used before discrete MI for continuous features. Deterministic; miSeed unused.
 */
export function equalFrequencyBins(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  nBins: number = FACTORY_FEATURE_SELECT.miBins,
): { bins: number[]; valid: boolean[]; nBins: number } {
  if (nBins < 1) throw new Error("nBins must be ≥ 1");
  const finite: number[] = [];
  for (let i = 0; i < values.length; i++) {
    if (valid[i] && Number.isFinite(values[i]!)) finite.push(values[i]!);
  }
  if (finite.length === 0) {
    return {
      bins: values.map(() => 0),
      valid: values.map(() => false),
      nBins,
    };
  }
  finite.sort((a, b) => a - b);
  const edges: number[] = [];
  for (let b = 1; b < nBins; b++) {
    const p = b / nBins;
    // type-7 on sorted finite via Wasm
    const ptr = alloc(exports, finite.length * 8);
    writeF64(exports, ptr, finite);
    const out = alloc(exports, 8);
    const rc = exports.quantileType7(ptr, finite.length, p, out);
    if (rc !== 0) throw new FeatureSelectError(rc, "miQuantile");
    edges.push(readF64(exports, out, 1)[0]!);
  }
  const bins: number[] = [];
  const outValid: boolean[] = [];
  for (let i = 0; i < values.length; i++) {
    if (!valid[i] || !Number.isFinite(values[i]!)) {
      bins.push(0);
      outValid.push(false);
      continue;
    }
    let bin = 0;
    const v = values[i]!;
    while (bin < edges.length && v >= edges[bin]!) bin++;
    bins.push(bin);
    outValid.push(true);
  }
  return { bins, valid: outValid, nBins };
}

export function mutualInfoDiscrete(
  exports: EngineExports,
  xBins: number[],
  xValid: boolean[],
  y: number[],
  yValid: boolean[],
  nXBins: number,
  nClasses: number,
): number {
  const n = xBins.length;
  const xPtr = alloc(exports, n * 8);
  writeF64(exports, xPtr, xBins);
  const xMask = packValid(exports, xValid);
  const yPtr = alloc(exports, n * 8);
  writeF64(exports, yPtr, y);
  const yMask = packValid(exports, yValid);
  const contingency = alloc(exports, nXBins * nClasses * 4);
  const outMi = alloc(exports, 8);
  requireOk(
    exports.featureMutualInfoDiscrete(
      xPtr,
      xMask,
      yPtr,
      yMask,
      n,
      nXBins,
      nClasses,
      contingency,
      outMi,
    ),
    "mutualInfo",
  );
  return readF64(exports, outMi, 1)[0]!;
}

/**
 * Mutual information for continuous features vs discrete labels:
 * equal-frequency bin each column (factory 10 bins), then discrete–discrete MI (nats).
 * Deterministic; FACTORY miSeed=0 reserved for a future kNN estimator.
 */
export function mutualInfoClassifScores(
  exports: EngineExports,
  X: number[],
  validX: boolean[],
  y: number[],
  validY: boolean[],
  nRows: number,
  nCols: number,
  nClasses: number,
  nBins: number = FACTORY_FEATURE_SELECT.miBins,
): number[] {
  const scores: number[] = [];
  for (let j = 0; j < nCols; j++) {
    const col: number[] = [];
    const colValid: boolean[] = [];
    for (let i = 0; i < nRows; i++) {
      col.push(X[i * nCols + j]!);
      colValid.push(validX[i * nCols + j]!);
    }
    const binned = equalFrequencyBins(exports, col, colValid, nBins);
    scores.push(
      mutualInfoDiscrete(
        exports,
        binned.bins,
        binned.valid,
        y,
        validY,
        binned.nBins,
        nClasses,
      ),
    );
  }
  return scores;
}

export function selectFromScores(
  exports: EngineExports,
  scores: number[],
  mode: "k_best" | "percentile",
  kOrPercentile: number,
): boolean[] {
  const nCols = scores.length;
  const sPtr = alloc(exports, nCols * 8);
  writeF64(exports, sPtr, scores);
  const outKeep = alloc(exports, nCols);
  const order = alloc(exports, nCols * 4);
  requireOk(
    exports.featureSelectFromScores(
      sPtr,
      nCols,
      mode === "k_best" ? 0 : 1,
      kOrPercentile,
      outKeep,
      order,
    ),
    "selectFromScores",
  );
  return readKeep(exports, outKeep, nCols);
}

export function selectKBest(
  exports: EngineExports,
  scores: number[],
  k: number = FACTORY_FEATURE_SELECT.selectK,
): boolean[] {
  const kk = Math.min(k, scores.length);
  return selectFromScores(exports, scores, "k_best", kk);
}

export function selectPercentile(
  exports: EngineExports,
  scores: number[],
  percentile: number = FACTORY_FEATURE_SELECT.selectPercentile,
): boolean[] {
  return selectFromScores(exports, scores, "percentile", percentile);
}

/**
 * RFE with OLS coefficients (P-30). Estimator must expose coefficients —
 * LinearRegression via Wasm SVD is the shipped certain path.
 * Stops when `nFeaturesToSelect` remain (default: 1).
 */
export function rfeLinear(
  exports: EngineExports,
  X: number[],
  y: number[],
  nRows: number,
  nCols: number,
  options: {
    nFeaturesToSelect?: number;
    step?: number;
    fitIntercept?: boolean;
  } = {},
): { keep: boolean[]; ranking: number[] } {
  const nSelect = options.nFeaturesToSelect ?? 1;
  const step = options.step ?? FACTORY_FEATURE_SELECT.rfeStep;
  if (nSelect < 1 || nSelect > nCols) throw new Error("nFeaturesToSelect");
  const keep = Array.from({ length: nCols }, () => true);
  const ranking = Array.from({ length: nCols }, () => 0);
  let rank = nCols;
  while (keep.filter(Boolean).length > nSelect) {
    const active = keep.map((k, j) => (k ? j : -1)).filter((j) => j >= 0);
    const nActive = active.length;
    const Xsub: number[] = [];
    for (let i = 0; i < nRows; i++) {
      for (const j of active) Xsub.push(X[i * nCols + j]!);
    }
    const fit = fitLinearSvd(exports, Xsub, y, nActive, {
      fitIntercept: options.fitIntercept ?? true,
    });
    const coefFull = new Array(nCols).fill(0);
    for (let a = 0; a < nActive; a++) coefFull[active[a]!] = fit.coef[a]!;
    const cPtr = alloc(exports, nCols * 8);
    writeF64(exports, cPtr, coefFull);
    const keepPtr = packValid(exports, keep);
    const order = alloc(exports, nCols * 4);
    const drop = Math.min(step, nActive - nSelect);
    requireOk(
      exports.featureRfeStep(cPtr, nCols, keepPtr, drop, order),
      "rfeStep",
    );
    const next = readKeep(exports, keepPtr, nCols);
    for (let j = 0; j < nCols; j++) {
      if (keep[j] && !next[j]) {
        ranking[j] = rank;
        rank--;
      }
      keep[j] = next[j]!;
    }
  }
  for (let j = 0; j < nCols; j++) {
    if (keep[j] && ranking[j] === 0) ranking[j] = rank;
  }
  return { keep, ranking };
}

/**
 * Model-based selection: keep features whose |coef| ≥ threshold.
 * Factory threshold = median |coef| among non-zero (P-30).
 */
export function modelBasedLinear(
  exports: EngineExports,
  X: number[],
  y: number[],
  nRows: number,
  nCols: number,
  options: { threshold?: number | "median"; fitIntercept?: boolean } = {},
): { keep: boolean[]; coef: number[]; threshold: number } {
  const fit = fitLinearSvd(exports, X, y, nCols, {
    fitIntercept: options.fitIntercept ?? true,
  });
  const abs = fit.coef.map((c) => Math.abs(c));
  let thr: number;
  if (options.threshold === undefined || options.threshold === "median") {
    const sorted = [...abs].sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    thr =
      sorted.length % 2 === 0
        ? (sorted[mid - 1]! + sorted[mid]!) / 2
        : sorted[mid]!;
  } else {
    thr = options.threshold;
  }
  return {
    keep: abs.map((a) => a >= thr),
    coef: fit.coef,
    threshold: thr,
  };
}

/** Project row-major matrix onto kept columns. */
export function projectKept(
  X: number[],
  nRows: number,
  nCols: number,
  keep: boolean[],
): { X: number[]; nCols: number; indices: number[] } {
  const indices = keep.map((k, j) => (k ? j : -1)).filter((j) => j >= 0);
  const out: number[] = [];
  for (let i = 0; i < nRows; i++) {
    for (const j of indices) out.push(X[i * nCols + j]!);
  }
  return { X: out, nCols: indices.length, indices };
}
