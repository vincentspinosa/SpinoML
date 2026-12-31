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
