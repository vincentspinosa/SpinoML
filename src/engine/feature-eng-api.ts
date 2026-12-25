/**
 * Host wrappers for P-20 / P-17 feature engineering.
 * Lag, rolling, and cumulative require an order-confirmed sequence:
 * host must pass rows already sorted by the confirmed order column.
 * No JS numerical fallback.
 */

import type { EngineExports } from "./types";
import { alloc, readF64, writeF64, writeI32 } from "./memory";

export class FeatureEngError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(`Wasm feature-eng ${label} failed with code ${code}`);
    this.name = "FeatureEngError";
  }
}

export const FACTORY_FEATURE_ENG = {
  lag: 1,
  rollWindow: 3,
  polyDegree: 2,
} as const;

export type RollKind = "mean" | "sum" | "min" | "max" | "std" | "median" | "var";
export type CumKind = "sum" | "mean" | "min" | "max";

const ROLL_CODE: Record<RollKind, number> = {
  mean: 0,
  sum: 1,
  min: 2,
  max: 3,
  std: 4,
  median: 5,
  var: 6,
};

const CUM_CODE: Record<CumKind, number> = {
  sum: 0,
  mean: 1,
  min: 2,
  max: 3,
};

function packValid(exports: EngineExports, valid: boolean[]): number {
  const ptr = alloc(exports, valid.length);
  const view = new Uint8Array(exports.memory.buffer, ptr, valid.length);
  for (let i = 0; i < valid.length; i++) view[i] = valid[i] ? 1 : 0;
  return ptr;
}

function readValid(exports: EngineExports, ptr: number, n: number): boolean[] {
  const view = new Uint8Array(exports.memory.buffer, ptr, n);
  return Array.from(view, (v) => v !== 0);
}

function requireOk(code: number, label: string): void {
  if (code !== 0) throw new FeatureEngError(code, label);
}

/** Powers x²…x^degree for one column. Degree 2…5. */
export function polynomialPowers(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  degree: number = FACTORY_FEATURE_ENG.polyDegree,
): { columns: number[][]; valid: boolean[][] } {
  const n = values.length;
  const nOut = degree - 1;
  const vPtr = alloc(exports, Math.max(n, 1) * 8);
  writeF64(exports, vPtr, values);
  const mask = packValid(exports, valid);
  const out = alloc(exports, Math.max(n * nOut, 1) * 8);
  const outV = alloc(exports, Math.max(n * nOut, 1));
  requireOk(
    exports.featurePolynomialPowers(vPtr, mask, n, degree, out, outV),
    "polynomial",
  );
  const flat = Array.from(readF64(exports, out, n * nOut));
  const vflat = readValid(exports, outV, n * nOut);
  const columns: number[][] = [];
  const colValid: boolean[][] = [];
  for (let p = 0; p < nOut; p++) {
    const col: number[] = [];
    const cv: boolean[] = [];
    for (let i = 0; i < n; i++) {
      col.push(flat[i * nOut + p]!);
      cv.push(vflat[i * nOut + p]!);
    }
    columns.push(col);
    colValid.push(cv);
  }
  return { columns, valid: colValid };
}

/** Pairwise products of selected columns (row-major X). */
export function pairwiseInteractions(
  exports: EngineExports,
  X: number[],
  valid: boolean[],
  nRows: number,
  nCols: number,
  colIndices: number[],
): { columns: number[][]; valid: boolean[][]; pairs: [number, number][] } {
  if (colIndices.length < 2) throw new Error("need ≥2 columns");
  const nSel = colIndices.length;
  const nPairs = (nSel * (nSel - 1)) / 2;
  const xPtr = alloc(exports, X.length * 8);
  writeF64(exports, xPtr, X);
  const vPtr = packValid(exports, valid);
  const idxPtr = alloc(exports, nSel * 4);
  writeI32(exports, idxPtr, colIndices);
  const out = alloc(exports, Math.max(nRows * nPairs, 1) * 8);
  const outV = alloc(exports, Math.max(nRows * nPairs, 1));
  requireOk(
    exports.featurePairwiseInteractions(
      xPtr,
      vPtr,
      nRows,
      nCols,
      idxPtr,
      nSel,
      out,
      outV,
    ),
    "interactions",
  );
  const flat = Array.from(readF64(exports, out, nRows * nPairs));
  const vflat = readValid(exports, outV, nRows * nPairs);
  const pairs: [number, number][] = [];
  for (let a = 0; a < nSel; a++) {
    for (let b = a + 1; b < nSel; b++) {
      pairs.push([colIndices[a]!, colIndices[b]!]);
    }
  }
  const columns: number[][] = [];
  const colValid: boolean[][] = [];
  for (let p = 0; p < nPairs; p++) {
    const col: number[] = [];
    const cv: boolean[] = [];
    for (let i = 0; i < nRows; i++) {
      col.push(flat[i * nPairs + p]!);
      cv.push(vflat[i * nPairs + p]!);
    }
    columns.push(col);
    colValid.push(cv);
  }
  return { columns, valid: colValid, pairs };
}

/**
 * Lag on an order-confirmed sequence (P-20). Factory lag=1.
 * Caller must sort by confirmed order column before calling.
 */
export function lagFeature(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  lag: number = FACTORY_FEATURE_ENG.lag,
): { values: number[]; valid: boolean[] } {
  const n = values.length;
  const vPtr = alloc(exports, Math.max(n, 1) * 8);
  writeF64(exports, vPtr, values);
  const mask = packValid(exports, valid);
  const out = alloc(exports, Math.max(n, 1) * 8);
  const outV = alloc(exports, Math.max(n, 1));
  requireOk(exports.featureLag(vPtr, mask, n, lag, out, outV), "lag");
  return {
    values: Array.from(readF64(exports, out, n)),
    valid: readValid(exports, outV, n),
  };
}

/**
 * Trailing rolling window on order-confirmed sequence (P-17).
 * Factory window=3, minPeriods=window.
 */
export function rollingFeature(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  options: {
    window?: number;
    minPeriods?: number;
    skipMissing?: boolean;
    kind?: RollKind;
  } = {},
): { values: number[]; valid: boolean[] } {
  const n = values.length;
  const window = options.window ?? FACTORY_FEATURE_ENG.rollWindow;
  const minPeriods = options.minPeriods ?? window;
  const vPtr = alloc(exports, Math.max(n, 1) * 8);
  writeF64(exports, vPtr, values);
  const mask = packValid(exports, valid);
  const scratch = alloc(exports, Math.max(window, 1) * 8);
  const out = alloc(exports, Math.max(n, 1) * 8);
  const outV = alloc(exports, Math.max(n, 1));
  requireOk(
    exports.featureRolling(
      vPtr,
      mask,
      n,
      window,
      minPeriods,
      options.skipMissing ? 1 : 0,
      ROLL_CODE[options.kind ?? "mean"],
      scratch,
      out,
      outV,
    ),
    "rolling",
  );
  return {
    values: Array.from(readF64(exports, out, n)),
    valid: readValid(exports, outV, n),
  };
}

/** Cumulative ops on order-confirmed sequence (P-17). */
export function cumulativeFeature(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  options: { kind?: CumKind; skipMissing?: boolean } = {},
): { values: number[]; valid: boolean[] } {
  const n = values.length;
  const vPtr = alloc(exports, Math.max(n, 1) * 8);
  writeF64(exports, vPtr, values);
  const mask = packValid(exports, valid);
  const out = alloc(exports, Math.max(n, 1) * 8);
  const outV = alloc(exports, Math.max(n, 1));
  requireOk(
    exports.featureCumulative(
      vPtr,
      mask,
      n,
      CUM_CODE[options.kind ?? "sum"],
      options.skipMissing ? 1 : 0,
      out,
      outV,
    ),
    "cumulative",
  );
  return {
    values: Array.from(readF64(exports, out, n)),
    valid: readValid(exports, outV, n),
  };
}


/** x_t − x_{t−k} ("diff") or x_t / x_{t−k} − 1 ("pct_change"), k ≥ 1 (pandas semantics). */
export function diffFeature(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  k: number,
  mode: "diff" | "pct_change",
): { values: number[]; valid: boolean[] } {
  const n = values.length;
  const vPtr = alloc(exports, Math.max(n, 1) * 8);
  writeF64(exports, vPtr, values);
  const mask = packValid(exports, valid);
  const out = alloc(exports, Math.max(n, 1) * 8);
  const outV = alloc(exports, Math.max(n, 1));
  requireOk(exports.featureDiff(vPtr, mask, n, k, mode === "diff" ? 0 : 1, out, outV), "diff");
  return { values: Array.from(readF64(exports, out, n)), valid: readValid(exports, outV, n) };
}


/** Monomials Π x_j^e_j for each exponent row (n×k row-major X). Returns term-major columns. */
export function monomialFeatures(
  exports: EngineExports,
  X: number[],
  valid: boolean[],
  n: number,
  k: number,
  exponents: number[][],
): { columns: number[][]; valid: boolean[][] } {
  const t = exponents.length;
  const xPtr = alloc(exports, Math.max(X.length, 1) * 8);
  writeF64(exports, xPtr, X);
  const mask = packValid(exports, valid);
  const ePtr = alloc(exports, Math.max(t * k, 1) * 4);
  writeI32(exports, ePtr, exponents.flat());
  const out = alloc(exports, Math.max(t * n, 1) * 8);
  const outV = alloc(exports, Math.max(t * n, 1));
  requireOk(exports.featureMonomials(xPtr, mask, n, k, ePtr, t, out, outV), "monomials");
  const vals = readF64(exports, out, t * n);
  const oks = readValid(exports, outV, t * n);
  return {
    columns: Array.from({ length: t }, (_, j) => Array.from(vals.subarray(j * n, (j + 1) * n))),
    valid: Array.from({ length: t }, (_, j) => oks.slice(j * n, (j + 1) * n)),
  };
}
