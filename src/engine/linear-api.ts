/**
 * Host wrappers for Wasm Linear Regression / Ridge.
 * No JS numerical fallback — fit and predict run in Wasm.
 */

import type { EngineExports } from "./types";
import { alloc, readF64, writeF64 } from "./memory";

/**
 * A power of two s such that X / s has its largest |value| near 1, when X holds values far from 1
 * (|x| above 1e100 or below 1e-100); otherwise 1. Dividing by a power of two is exact, so the scaled
 * problem has exactly the same relative singular values (and rank decisions) as the original one, while
 * the sums of squares of the decomposition stay inside the floating-point range.
 */
export function pow2ScaleOf(X: readonly number[]): number {
  let big = 0;
  for (const v of X) if (Number.isFinite(v) && Math.abs(v) > big) big = Math.abs(v);
  return big > 1e100 || (big > 0 && big < 1e-100) ? 2 ** Math.round(Math.log2(big)) : 1;
}

export class LinearFitError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(
      code === -5
        ? "The calculation did not converge: the columns have very different sizes, or there are more columns than rows. Scale the columns first (scale_standard), or leave some out."
        : `Wasm linear ${label} failed with code ${code}`,
    );
    this.name = "LinearFitError";
  }
}

export interface LinearFitResult {
  coef: number[];
  intercept: number;
  rank: number;
}

/**
 * Mirrors the kernel's `linearScratchCells`: 3mn + min(m,n)² + 4(m+n) + 64.
 */
function scratchBytes(m: number, n: number): number {
  const k = Math.min(m, n);
  return (3 * m * n + k * k + 4 * (m + n) + 64) * 8;
}

/**
 * OLS (alpha=0) or Ridge (alpha>0) via SVD.
 * X is row-major m×n. Factory: fitIntercept true, tol = eps (cutoff eps·max(m,n)·σmax without a penalty, not read with one).
 */
export function fitLinearSvd(
  exports: EngineExports,
  X: number[],
  y: number[],
  nFeatures: number,
  options: {
    fitIntercept?: boolean;
    alpha?: number;
    tol?: number;
    sampleWeights?: number[];
  } = {},
): LinearFitResult {
  const m = y.length;
  const n = nFeatures;
  if (X.length !== m * n) {
    throw new Error(`X length ${X.length} != m*n (${m}*${n})`);
  }
  const fitIntercept = options.fitIntercept ?? true;
  // X / s with α / s² is the same least-squares (or ridge) problem, with coefficients s × the original's.
  const s = pow2ScaleOf(X);
  const alpha = Math.min((options.alpha ?? 0) / s / s, Number.MAX_VALUE);
  const tol = options.tol ?? FACTORY_LINEAR_REGRESSION.tol;
  const xPtr = alloc(exports, X.length * 8);
  const yPtr = alloc(exports, m * 8);
  writeF64(exports, xPtr, s === 1 ? X : X.map((v) => v / s));
  writeF64(exports, yPtr, y);
  let wPtr = 0;
  if (options.sampleWeights) {
    if (options.sampleWeights.length !== m) {
      throw new Error("sampleWeights length must match y");
    }
    wPtr = alloc(exports, m * 8);
    writeF64(exports, wPtr, options.sampleWeights);
  }
  const scratch = alloc(exports, scratchBytes(m, n));
  const coefPtr = alloc(exports, n * 8);
  const interceptPtr = alloc(exports, 8);
  const rankPtr = alloc(exports, 8);
  const rc = exports.linearFitSvd(
    xPtr,
    yPtr,
    m,
    n,
    wPtr,
    fitIntercept ? 1 : 0,
    alpha,
    tol,
    scratch,
    coefPtr,
    interceptPtr,
    rankPtr,
  );
  if (rc !== 0) throw new LinearFitError(rc, alpha === 0 ? "ols" : "ridge");
  return {
    coef: Array.from(readF64(exports, coefPtr, n), (c) => c / s),
    intercept: readF64(exports, interceptPtr, 1)[0]!,
    rank: readF64(exports, rankPtr, 1)[0]!,
  };
}

export function predictLinear(
  exports: EngineExports,
  X: number[],
  coef: number[],
  intercept: number,
): number[] {
  const n = coef.length;
  if (n === 0) throw new Error("empty coef");
  if (X.length % n !== 0) throw new Error("X not multiple of n_features");
  const m = X.length / n;
  const xPtr = alloc(exports, X.length * 8);
  const cPtr = alloc(exports, n * 8);
  const out = alloc(exports, m * 8);
  writeF64(exports, xPtr, X);
  writeF64(exports, cPtr, coef);
  const rc = exports.linearPredict(xPtr, cPtr, intercept, m, n, out);
  if (rc !== 0) throw new LinearFitError(rc, "predict");
  return Array.from(readF64(exports, out, m));
}

/**
 * tol = machine epsilon: singular values ≤ eps · max(m, n) · σ_max are
 * treated as zero, as scikit-learn LinearRegression (lstsq cond = max(m,n)·eps).
 */
export const FACTORY_LINEAR_REGRESSION = {
  fitIntercept: true,
  positive: false,
  tol: Number.EPSILON,
} as const;

export const FACTORY_RIDGE = {
  alpha: 1.0,
  fitIntercept: true,
  solver: "svd" as const,
  positive: false,
} as const;
