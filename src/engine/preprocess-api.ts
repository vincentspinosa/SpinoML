/**
 * Host wrappers for Wasm preprocessing kernels.
 * All numerical work executes in Wasm — no JS math fallback.
 */

import type { EngineExports } from "./types";
import { alloc, readF64, writeF64 } from "./memory";

export class PreprocessKernelError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(`Wasm preprocess ${label} failed with code ${code}`);
    this.name = "PreprocessKernelError";
  }
}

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

function requireOk(code: number, label: string, allowWarn = false): number {
  if (code === 0) return 0;
  if (allowWarn && code === 1) return 1; // WARN_CONSTANT
  throw new PreprocessKernelError(code, label);
}

export interface FitScaleResult {
  params: number[];
  constant: boolean;
}

export function fitStandard(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
): FitScaleResult {
  const n = values.length;
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  const scratch = alloc(exports, n * 8);
  const meanPtr = alloc(exports, 8);
  const stdPtr = alloc(exports, 8);
  writeF64(exports, vPtr, values);
  const rc = exports.fitMeanPopStd(vPtr, mask, n, scratch, meanPtr, stdPtr);
  requireOk(rc, "fitMeanPopStd", true);
  return {
    params: [readF64(exports, meanPtr, 1)[0]!, readF64(exports, stdPtr, 1)[0]!],
    constant: rc === 1,
  };
}

export function transformCenterScale(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  center: number,
  scale: number,
): { values: number[]; valid: boolean[] } {
  const n = values.length;
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  const out = alloc(exports, n * 8);
  const outValid = alloc(exports, n);
  writeF64(exports, vPtr, values);
  requireOk(
    exports.transformCenterScale(vPtr, mask, n, center, scale, out, outValid),
    "transformCenterScale",
  );
  return {
    values: Array.from(readF64(exports, out, n)),
    valid: readValid(exports, outValid, n),
  };
}

export function fitMinMax(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
): FitScaleResult {
  const n = values.length;
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  const scratch = alloc(exports, n * 8);
  const minPtr = alloc(exports, 8);
  const maxPtr = alloc(exports, 8);
  writeF64(exports, vPtr, values);
  const rc = exports.fitMinMax(vPtr, mask, n, scratch, minPtr, maxPtr);
  requireOk(rc, "fitMinMax", true);
  return {
    params: [readF64(exports, minPtr, 1)[0]!, readF64(exports, maxPtr, 1)[0]!],
    constant: rc === 1,
  };
}

export function transformMinMax(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  dataMin: number,
  dataMax: number,
  rangeLow: number,
  rangeHigh: number,
): { values: number[]; valid: boolean[] } {
  const n = values.length;
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  const out = alloc(exports, n * 8);
  const outValid = alloc(exports, n);
  writeF64(exports, vPtr, values);
  requireOk(
    exports.transformMinMax(
      vPtr,
      mask,
      n,
      dataMin,
      dataMax,
      rangeLow,
      rangeHigh,
      out,
      outValid,
    ),
    "transformMinMax",
  );
  return {
    values: Array.from(readF64(exports, out, n)),
    valid: readValid(exports, outValid, n),
  };
}

export function fitRobust(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
): FitScaleResult {
  const n = values.length;
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  const scratch = alloc(exports, (n + 2) * 8);
  const medPtr = alloc(exports, 8);
  const iqrPtr = alloc(exports, 8);
  writeF64(exports, vPtr, values);
  const rc = exports.fitRobust(vPtr, mask, n, scratch, medPtr, iqrPtr);
  requireOk(rc, "fitRobust", true);
  return {
    params: [readF64(exports, medPtr, 1)[0]!, readF64(exports, iqrPtr, 1)[0]!],
    constant: rc === 1,
  };
}

export function fitMaxAbs(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
): FitScaleResult {
  const n = values.length;
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  const out = alloc(exports, 8);
  writeF64(exports, vPtr, values);
  const rc = exports.fitMaxAbs(vPtr, mask, n, out);
  requireOk(rc, "fitMaxAbs", true);
  return { params: [readF64(exports, out, 1)[0]!], constant: rc === 1 };
}

export function fitDecimalScale(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
): FitScaleResult {
  const n = values.length;
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  const out = alloc(exports, 8);
  writeF64(exports, vPtr, values);
  const rc = exports.fitDecimalScale(vPtr, mask, n, out);
  requireOk(rc, "fitDecimalScale", true);
  return { params: [readF64(exports, out, 1)[0]!], constant: rc === 1 };
}

export function fitPareto(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
): FitScaleResult {
  const n = values.length;
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  const scratch = alloc(exports, n * 8);
  const meanPtr = alloc(exports, 8);
  const scalePtr = alloc(exports, 8);
  writeF64(exports, vPtr, values);
  const rc = exports.fitPareto(vPtr, mask, n, scratch, meanPtr, scalePtr);
  requireOk(rc, "fitPareto", true);
  return {
    params: [
      readF64(exports, meanPtr, 1)[0]!,
      readF64(exports, scalePtr, 1)[0]!,
    ],
    constant: rc === 1,
  };
}

/** x / 10^exp (decimal scaling; the exponent comes from fitDecimalScale). */
export function transformDivPow10(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  exp: number,
): { values: number[]; valid: boolean[] } {
  const n = values.length;
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  const out = alloc(exports, n * 8);
  const outValid = alloc(exports, n);
  writeF64(exports, vPtr, values);
  requireOk(exports.transformDivPow10(vPtr, mask, n, exp, out, outValid), "transformDivPow10");
  return {
    values: Array.from(readF64(exports, out, n)),
    valid: readValid(exports, outValid, n),
  };
}

export function transformDivide(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  divisor: number,
): { values: number[]; valid: boolean[] } {
  const n = values.length;
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  const out = alloc(exports, n * 8);
  const outValid = alloc(exports, n);
  writeF64(exports, vPtr, values);
  requireOk(
    exports.transformDivide(vPtr, mask, n, divisor, out, outValid),
    "transformDivide",
  );
  return {
    values: Array.from(readF64(exports, out, n)),
    valid: readValid(exports, outValid, n),
  };
}

export function fitImputeStat(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  kind: "mean" | "median",
): number {
  const n = values.length;
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  const scratch = alloc(exports, n * 8);
  const out = alloc(exports, 8);
  writeF64(exports, vPtr, values);
  requireOk(
    exports.fitImputeStat(vPtr, mask, n, kind === "mean" ? 0 : 1, scratch, out),
    "fitImputeStat",
  );
  return readF64(exports, out, 1)[0]!;
}

export function transformImpute(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  fill: number,
): { values: number[]; valid: boolean[]; indicator: boolean[] } {
  const n = values.length;
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  const out = alloc(exports, n * 8);
  const outValid = alloc(exports, n);
  const indicator = alloc(exports, n);
  writeF64(exports, vPtr, values);
  requireOk(
    exports.transformImputeConstant(
      vPtr,
      mask,
      n,
      fill,
      out,
      outValid,
      indicator,
    ),
    "transformImputeConstant",
  );
  return {
    values: Array.from(readF64(exports, out, n)),
    valid: readValid(exports, outValid, n),
    indicator: readValid(exports, indicator, n),
  };
}

export type UnaryKind = "log" | "log1p" | "log2" | "sqrt" | "log10";

export function transformUnary(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  kind: UnaryKind,
  shift = 0,
): { values: number[]; valid: boolean[] } {
  const kindId = { log: 0, log1p: 1, log2: 2, sqrt: 3, log10: 4 }[kind];
  const n = values.length;
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  const out = alloc(exports, n * 8);
  const outValid = alloc(exports, n);
  writeF64(exports, vPtr, values);
  requireOk(
    exports.transformUnary(vPtr, mask, n, kindId, shift, out, outValid),
    `transformUnary.${kind}`,
  );
  return {
    values: Array.from(readF64(exports, out, n)),
    valid: readValid(exports, outValid, n),
  };
}

export function forwardFill(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  limit = -1,
): { values: number[]; valid: boolean[] } {
  const n = values.length;
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  const out = alloc(exports, n * 8);
  const outValid = alloc(exports, n);
  writeF64(exports, vPtr, values);
  requireOk(
    exports.forwardFill(vPtr, mask, n, limit, out, outValid),
    "forwardFill",
  );
  return {
    values: Array.from(readF64(exports, out, n)),
    valid: readValid(exports, outValid, n),
  };
}

export function backwardFill(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  limit = -1,
): { values: number[]; valid: boolean[] } {
  const n = values.length;
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  const out = alloc(exports, n * 8);
  const outValid = alloc(exports, n);
  writeF64(exports, vPtr, values);
  requireOk(
    exports.backwardFill(vPtr, mask, n, limit, out, outValid),
    "backwardFill",
  );
  return {
    values: Array.from(readF64(exports, out, n)),
    valid: readValid(exports, outValid, n),
  };
}

/**
 * Interior gaps filled linearly. With `x` (order values, rows sorted by x),
 * spacing follows x; a non-finite x leaves that row missing. Without `x`,
 * spacing is the row index.
 */
export function linearInterpolate(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  x?: number[],
): { values: number[]; valid: boolean[] } {
  const n = values.length;
  if (x && x.length !== n) throw new Error("linearInterpolate: x length mismatch");
  const xPtr = alloc(exports, Math.max(1, n) * 8);
  if (x) writeF64(exports, xPtr, x.map((v) => (Number.isFinite(v) ? v : NaN)));
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  const out = alloc(exports, n * 8);
  const outValid = alloc(exports, n);
  writeF64(exports, vPtr, values);
  requireOk(
    exports.linearInterpolate(vPtr, mask, n, out, outValid, xPtr, x ? 1 : 0),
    "linearInterpolate",
  );
  return {
    values: Array.from(readF64(exports, out, n)),
    valid: readValid(exports, outValid, n),
  };
}

export function roundHalfAway(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  decimals: number,
): { values: number[]; valid: boolean[] } {
  const n = values.length;
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  const out = alloc(exports, n * 8);
  const outValid = alloc(exports, n);
  writeF64(exports, vPtr, values);
  requireOk(
    exports.transformRoundHalfAway(vPtr, mask, n, decimals, out, outValid),
    "transformRoundHalfAway",
  );
  return {
    values: Array.from(readF64(exports, out, n)),
    valid: readValid(exports, outValid, n),
  };
}

export function transformPower(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  exponent: number,
  shift = 0,
): { values: number[]; valid: boolean[] } {
  const n = values.length;
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  const out = alloc(exports, n * 8);
  const outValid = alloc(exports, n);
  writeF64(exports, vPtr, values);
  requireOk(
    exports.transformPower(vPtr, mask, n, exponent, shift, out, outValid),
    "transformPower",
  );
  return {
    values: Array.from(readF64(exports, out, n)),
    valid: readValid(exports, outValid, n),
  };
}

export function transformAverageRank(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
): { values: number[]; valid: boolean[] } {
  const n = values.length;
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  // scratch: k f64 + k i32 + k i32  ≤ n*8 + n*4 + n*4 = n*16
  const scratch = alloc(exports, n * 16 + 16);
  const out = alloc(exports, n * 8);
  const outValid = alloc(exports, n);
  writeF64(exports, vPtr, values);
  requireOk(
    exports.transformAverageRank(vPtr, mask, n, scratch, out, outValid),
    "transformAverageRank",
  );
  return {
    values: Array.from(readF64(exports, out, n)),
    valid: readValid(exports, outValid, n),
  };
}

export function fitColumnNorm(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  which: "l1" | "l2" | "linf",
): FitScaleResult {
  const id = which === "l1" ? 1 : which === "l2" ? 2 : 3;
  const n = values.length;
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  const out = alloc(exports, 8);
  writeF64(exports, vPtr, values);
  const rc = exports.fitColumnNorm(vPtr, mask, n, id, out);
  requireOk(rc, "fitColumnNorm", true);
  return { params: [readF64(exports, out, 1)[0]!], constant: rc === 1 };
}

export function transformRowL2(
  exports: EngineExports,
  matrix: number[],
  valid: boolean[],
  rows: number,
  cols: number,
): { values: number[]; valid: boolean[] } {
  if (matrix.length !== rows * cols || valid.length !== rows * cols) {
    throw new Error("row-L2 shape mismatch");
  }
  const vPtr = alloc(exports, matrix.length * 8);
  const mask = packValid(exports, valid);
  const out = alloc(exports, matrix.length * 8);
  const outValid = alloc(exports, matrix.length);
  writeF64(exports, vPtr, matrix);
  requireOk(
    exports.transformRowL2(vPtr, mask, rows, cols, out, outValid),
    "transformRowL2",
  );
  return {
    values: Array.from(readF64(exports, out, matrix.length)),
    valid: readValid(exports, outValid, matrix.length),
  };
}


/** Row-wise L1 / L2 / max normalization of a row-major matrix (sklearn Normalizer). */
export function transformRowNorm(
  exports: EngineExports,
  matrix: number[],
  valid: boolean[],
  rows: number,
  cols: number,
  norm: "l1" | "l2" | "max",
): { values: number[]; valid: boolean[] } {
  if (matrix.length !== rows * cols || valid.length !== rows * cols) throw new Error("matrix shape");
  const n = rows * cols;
  const mPtr = alloc(exports, Math.max(n, 1) * 8);
  writeF64(exports, mPtr, matrix);
  const mask = packValid(exports, valid);
  const out = alloc(exports, Math.max(n, 1) * 8);
  const outValid = alloc(exports, Math.max(n, 1));
  requireOk(
    exports.transformRowNorm(mPtr, mask, rows, cols, norm === "l1" ? 1 : norm === "l2" ? 2 : 3, out, outValid),
    "transformRowNorm",
  );
  return { values: Array.from(readF64(exports, out, n)), valid: readValid(exports, outValid, n) };
}

/** Clip to [lo, hi] (±Infinity for an open side). */
export function transformClip(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  lo: number,
  hi: number,
): { values: number[]; valid: boolean[] } {
  const n = values.length;
  const vPtr = alloc(exports, Math.max(n, 1) * 8);
  writeF64(exports, vPtr, values);
  const mask = packValid(exports, valid);
  const out = alloc(exports, Math.max(n, 1) * 8);
  const outValid = alloc(exports, Math.max(n, 1));
  requireOk(exports.transformClip(vPtr, mask, n, lo, hi, out, outValid), "transformClip");
  return { values: Array.from(readF64(exports, out, n)), valid: readValid(exports, outValid, n) };
}

/** 1 if x > threshold else 0 (sklearn Binarizer). */
export function transformBinarize(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  threshold: number,
): { values: number[]; valid: boolean[] } {
  const n = values.length;
  const vPtr = alloc(exports, Math.max(n, 1) * 8);
  writeF64(exports, vPtr, values);
  const mask = packValid(exports, valid);
  const out = alloc(exports, Math.max(n, 1) * 8);
  const outValid = alloc(exports, Math.max(n, 1));
  requireOk(exports.transformBinarize(vPtr, mask, n, threshold, out, outValid), "transformBinarize");
  return { values: Array.from(readF64(exports, out, n)), valid: readValid(exports, outValid, n) };
}
