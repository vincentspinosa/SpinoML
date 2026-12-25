/**
 * Host wrappers for Wasm Linear Regression / Ridge (A-LR, A-RI).
 * No JS numerical fallback — fit and predict run in Wasm.
 */

import type { EngineExports } from "./types";
import { alloc, readF64, writeF64 } from "./memory";

export class LinearFitError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(`Wasm linear ${label} failed with code ${code}`);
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
 * (The former estimate added m², i.e. 80 GB for 100 000 rows.)
 */
function scratchBytes(m: number, n: number): number {
  const k = Math.min(m, n);
  return (3 * m * n + k * k + 4 * (m + n) + 64) * 8;
}

/**
 * OLS (alpha=0) or Ridge (alpha>0) via SVD.
 * X is row-major m×n. Factory: fitIntercept true, tol = eps (OLS cutoff eps·max(m,n)·σmax) / unused for Ridge.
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
  const alpha = options.alpha ?? 0;
  const tol = options.tol ?? FACTORY_LINEAR_REGRESSION.tol;
  const xPtr = alloc(exports, X.length * 8);
  const yPtr = alloc(exports, m * 8);
  writeF64(exports, xPtr, X);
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
    coef: Array.from(readF64(exports, coefPtr, n)),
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
  tol: 1e-4,
  positive: false,
} as const;
