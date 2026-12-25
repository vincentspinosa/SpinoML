/**
 * Host wrappers for Wasm outlier detection / actions (P-26).
 * No JS numerical fallback — fit, detect, and apply run in Wasm.
 * Caller must pass training rows only when fitting for a predictive pipeline (F-52).
 */

import type { EngineExports } from "./types";
import { alloc, readF64, writeF64 } from "./memory";

export class OutlierError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(`Wasm outlier ${label} failed with code ${code}`);
    this.name = "OutlierError";
  }
}

export const FACTORY_OUTLIER = {
  zThreshold: 3.0,
  modZThreshold: 3.5,
  iqrMult: 1.5,
  percentileLo: 0.01,
  percentileHi: 0.99,
  replaceConst: 0.0,
  /** Iglewicz–Hoaglin: M = 0.6745·|x − median| / MAD (the bounds are median ± t·MAD / 0.6745). */
  modZK: 0.6745,
} as const;

export type OutlierMethod = "z" | "mod_z" | "iqr" | "percentile";
/**
 * - cap / winsorize: clip flagged values to the fitted bounds;
 * - replace: flagged values ← constant;
 * - set_missing: flagged values become missing (the former "remove");
 * - flag: values unchanged, the result carries an indicator column (`flags`);
 * - remove: values unchanged, `keepRows` marks the rows to keep (the operation
 *   drops the others from every column).
 */
export type OutlierAction =
  | "cap"
  | "winsorize"
  | "replace"
  | "set_missing"
  | "flag"
  | "remove";

/** Kernel action codes (outliers.ts). Kernel code 3 = set the cell missing. */
const ACTION_CODE: Record<OutlierAction, number> = {
  cap: 0,
  winsorize: 0, // identical to cap (P-26)
  replace: 1,
  flag: 2,
  set_missing: 3,
  remove: 2, // values untouched; rows dropped by the operation via keepRows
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

function readFlags(exports: EngineExports, ptr: number, n: number): boolean[] {
  return readValid(exports, ptr, n);
}

function requireOk(code: number, label: string): void {
  if (code !== 0) throw new OutlierError(code, label);
}

export interface OutlierFitState {
  method: OutlierMethod;
  /** Detection bounds / centers used by detect+apply. */
  mean?: number;
  std?: number;
  median?: number;
  mad?: number;
  lo: number;
  hi: number;
  threshold?: number;
  iqrMult?: number;
  pLo?: number;
  pHi?: number;
}

/** Subset column to fit rows (host gathers; Wasm never sees held-out rows). */
export function gatherRows(
  values: number[],
  valid: boolean[],
  rowIndices: number[],
): { values: number[]; valid: boolean[] } {
  const outV: number[] = [];
  const outM: boolean[] = [];
  for (const i of rowIndices) {
    outV.push(values[i]!);
    outM.push(valid[i]!);
  }
  return { values: outV, valid: outM };
}

export function fitOutlierZ(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  threshold: number = FACTORY_OUTLIER.zThreshold,
): OutlierFitState {
  const n = values.length;
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  const scratch = alloc(exports, Math.max(n, 1) * 8);
  const meanPtr = alloc(exports, 8);
  const stdPtr = alloc(exports, 8);
  writeF64(exports, vPtr, values);
  requireOk(
    exports.outlierFitZ(vPtr, mask, n, scratch, meanPtr, stdPtr),
    "fitZ",
  );
  const mean = readF64(exports, meanPtr, 1)[0]!;
  const std = readF64(exports, stdPtr, 1)[0]!;
  return {
    method: "z",
    mean,
    std,
    threshold,
    lo: mean - threshold * std,
    hi: mean + threshold * std,
  };
}

export function fitOutlierModZ(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  threshold: number = FACTORY_OUTLIER.modZThreshold,
): OutlierFitState {
  const n = values.length;
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  const scratch = alloc(exports, Math.max(n, 1) * 8);
  const medPtr = alloc(exports, 8);
  const madPtr = alloc(exports, 8);
  writeF64(exports, vPtr, values);
  requireOk(
    exports.outlierFitModZ(vPtr, mask, n, scratch, medPtr, madPtr),
    "fitModZ",
  );
  const median = readF64(exports, medPtr, 1)[0]!;
  const mad = readF64(exports, madPtr, 1)[0]!;
  const scale = mad / FACTORY_OUTLIER.modZK;
  return {
    method: "mod_z",
    median,
    mad,
    threshold,
    lo: median - threshold * scale,
    hi: median + threshold * scale,
  };
}

export function fitOutlierIqr(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  mult: number = FACTORY_OUTLIER.iqrMult,
): OutlierFitState {
  const n = values.length;
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  const scratch = alloc(exports, Math.max(n, 1) * 8);
  const loPtr = alloc(exports, 8);
  const hiPtr = alloc(exports, 8);
  writeF64(exports, vPtr, values);
  requireOk(
    exports.outlierFitIqr(vPtr, mask, n, mult, scratch, loPtr, hiPtr),
    "fitIqr",
  );
  return {
    method: "iqr",
    iqrMult: mult,
    lo: readF64(exports, loPtr, 1)[0]!,
    hi: readF64(exports, hiPtr, 1)[0]!,
  };
}

export function fitOutlierPercentile(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  pLo: number = FACTORY_OUTLIER.percentileLo,
  pHi: number = FACTORY_OUTLIER.percentileHi,
): OutlierFitState {
  const n = values.length;
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  const scratch = alloc(exports, Math.max(n, 1) * 8);
  const loPtr = alloc(exports, 8);
  const hiPtr = alloc(exports, 8);
  writeF64(exports, vPtr, values);
  requireOk(
    exports.outlierFitPercentile(vPtr, mask, n, pLo, pHi, scratch, loPtr, hiPtr),
    "fitPercentile",
  );
  return {
    method: "percentile",
    pLo,
    pHi,
    lo: readF64(exports, loPtr, 1)[0]!,
    hi: readF64(exports, hiPtr, 1)[0]!,
  };
}

export function detectOutliers(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  state: OutlierFitState,
): boolean[] {
  const n = values.length;
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  const flags = alloc(exports, n);
  writeF64(exports, vPtr, values);
  if (state.method === "z") {
    requireOk(
      exports.outlierDetectZ(
        vPtr,
        mask,
        n,
        state.mean!,
        state.std!,
        state.threshold ?? FACTORY_OUTLIER.zThreshold,
        flags,
      ),
      "detectZ",
    );
  } else if (state.method === "mod_z") {
    requireOk(
      exports.outlierDetectModZ(
        vPtr,
        mask,
        n,
        state.median!,
        state.mad!,
        state.threshold ?? FACTORY_OUTLIER.modZThreshold,
        flags,
      ),
      "detectModZ",
    );
  } else {
    requireOk(
      exports.outlierDetectBounds(vPtr, mask, n, state.lo, state.hi, flags),
      "detectBounds",
    );
  }
  return readFlags(exports, flags, n);
}

export function applyOutlierAction(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  flags: boolean[],
  action: OutlierAction,
  state: OutlierFitState,
  replaceConst: number = FACTORY_OUTLIER.replaceConst,
): { values: number[]; valid: boolean[]; flags: boolean[] } {
  const n = values.length;
  const vPtr = alloc(exports, n * 8);
  const mask = packValid(exports, valid);
  const flagPtr = packValid(exports, flags);
  const outV = alloc(exports, n * 8);
  const outMask = alloc(exports, n);
  writeF64(exports, vPtr, values);
  requireOk(
    exports.outlierApply(
      vPtr,
      mask,
      n,
      flagPtr,
      ACTION_CODE[action],
      state.lo,
      state.hi,
      replaceConst,
      outV,
      outMask,
    ),
    "apply",
  );
  return {
    values: Array.from(readF64(exports, outV, n)),
    valid: readValid(exports, outMask, n),
    flags,
  };
}

/** Fit on `fitRowIndices`, detect/apply on full column (P-26 + F-52). */
export function fitDetectApplyOutliers(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  method: OutlierMethod,
  action: OutlierAction,
  options: {
    fitRowIndices?: number[];
    zThreshold?: number;
    modZThreshold?: number;
    iqrMult?: number;
    pLo?: number;
    pHi?: number;
    replaceConst?: number;
  } = {},
): {
  state: OutlierFitState;
  flags: boolean[];
  values: number[];
  valid: boolean[];
  /** false for rows flagged under action "remove"; all true otherwise. */
  keepRows: boolean[];
  /** 1/0 indicator column (1 = flagged outlier). Missing input → 0. */
  indicator: number[];
} {
  const idx =
    options.fitRowIndices ??
    Array.from({ length: values.length }, (_, i) => i);
  const train = gatherRows(values, valid, idx);
  let state: OutlierFitState;
  if (method === "z") {
    state = fitOutlierZ(
      exports,
      train.values,
      train.valid,
      options.zThreshold ?? FACTORY_OUTLIER.zThreshold,
    );
  } else if (method === "mod_z") {
    state = fitOutlierModZ(
      exports,
      train.values,
      train.valid,
      options.modZThreshold ?? FACTORY_OUTLIER.modZThreshold,
    );
  } else if (method === "iqr") {
    state = fitOutlierIqr(
      exports,
      train.values,
      train.valid,
      options.iqrMult ?? FACTORY_OUTLIER.iqrMult,
    );
  } else {
    state = fitOutlierPercentile(
      exports,
      train.values,
      train.valid,
      options.pLo ?? FACTORY_OUTLIER.percentileLo,
      options.pHi ?? FACTORY_OUTLIER.percentileHi,
    );
  }
  const flags = detectOutliers(exports, values, valid, state);
  const applied = applyOutlierAction(
    exports,
    values,
    valid,
    flags,
    action,
    state,
    options.replaceConst ?? FACTORY_OUTLIER.replaceConst,
  );
  return {
    state,
    flags,
    values: applied.values,
    valid: applied.valid,
    keepRows: flags.map((f) => !(action === "remove" && f)),
    indicator: flags.map((f) => (f ? 1 : 0)),
  };
}
