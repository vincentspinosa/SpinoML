/**
 * Host wrappers for Wasm metrics (MET-01…MET-05). No JS numerical fallback.
 */

import type { EngineExports } from "./types";
import { alloc, readF64, writeF64, writeI32, readI32 } from "./memory";

export class MetricUndefinedError extends Error {
  constructor(readonly metric: string) {
    super(`Metric ${metric} is undefined`);
    this.name = "MetricUndefinedError";
  }
}

/** Kernel ERR_DOMAIN (engines/assembly/kernels.ts). */
const ERR_DOMAIN_CODE = -3;

export class MetricKernelError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(`Wasm metric ${label} failed with code ${code}`);
    this.name = "MetricKernelError";
  }
}

export interface MetricResult {
  value: number;
  excluded: number;
}

function packValid(exports: EngineExports, valid: boolean[]): number {
  const ptr = alloc(exports, valid.length);
  const view = new Uint8Array(exports.memory.buffer, ptr, valid.length);
  for (let i = 0; i < valid.length; i++) view[i] = valid[i] ? 1 : 0;
  return ptr;
}

function allValid(n: number): boolean[] {
  return Array.from({ length: n }, () => true);
}

function requireMetric(
  code: number,
  label: string,
  outPtr: number,
  exclPtr: number,
  exports: EngineExports,
): MetricResult {
  if (code === -20) throw new MetricUndefinedError(label);
  if (code !== 0) throw new MetricKernelError(code, label);
  return {
    value: readF64(exports, outPtr, 1)[0]!,
    excluded: readI32(exports, exclPtr, 1)[0]!,
  };
}

function pairCall(
  exports: EngineExports,
  y: number[],
  p: number[],
  validY: boolean[] | undefined,
  validP: boolean[] | undefined,
  fn: (
    y: number,
    p: number,
    vy: number,
    vp: number,
    n: number,
    scratch: number,
    out: number,
    excl: number,
  ) => number,
  label: string,
): MetricResult {
  if (y.length !== p.length) throw new Error("y/p length mismatch");
  const n = y.length;
  const yPtr = alloc(exports, n * 8);
  const pPtr = alloc(exports, n * 8);
  writeF64(exports, yPtr, y);
  writeF64(exports, pPtr, p);
  const vy = packValid(exports, validY ?? allValid(n));
  const vp = packValid(exports, validP ?? allValid(n));
  const scratch = alloc(exports, n * 24 * 8 + 64);
  const out = alloc(exports, 8);
  const excl = alloc(exports, 4);
  const rc = fn(yPtr, pPtr, vy, vp, n, scratch, out, excl);
  return requireMetric(rc, label, out, excl, exports);
}

export function mae(
  exports: EngineExports,
  y: number[],
  p: number[],
  validY?: boolean[],
  validP?: boolean[],
): MetricResult {
  return pairCall(exports, y, p, validY, validP, exports.metricMae.bind(exports), "mae");
}

export function mse(
  exports: EngineExports,
  y: number[],
  p: number[],
  validY?: boolean[],
  validP?: boolean[],
): MetricResult {
  return pairCall(exports, y, p, validY, validP, exports.metricMse.bind(exports), "mse");
}

export function rmse(
  exports: EngineExports,
  y: number[],
  p: number[],
  validY?: boolean[],
  validP?: boolean[],
): MetricResult {
  return pairCall(exports, y, p, validY, validP, exports.metricRmse.bind(exports), "rmse");
}

export function r2(
  exports: EngineExports,
  y: number[],
  p: number[],
  validY?: boolean[],
  validP?: boolean[],
): MetricResult {
  return pairCall(exports, y, p, validY, validP, exports.metricR2.bind(exports), "r2");
}

export function adjustedR2(
  exports: EngineExports,
  r2Value: number,
  n: number,
  nFeaturesExclIntercept: number,
): number {
  const out = alloc(exports, 8);
  const rc = exports.metricAdjustedR2(r2Value, n, nFeaturesExclIntercept, out);
  if (rc === -20) throw new MetricUndefinedError("adjusted_r2");
  if (rc !== 0) throw new MetricKernelError(rc, "adjusted_r2");
  return readF64(exports, out, 1)[0]!;
}

export function mape(
  exports: EngineExports,
  y: number[],
  p: number[],
  validY?: boolean[],
  validP?: boolean[],
): MetricResult {
  return pairCall(exports, y, p, validY, validP, exports.metricMape.bind(exports), "mape");
}

export function smape(
  exports: EngineExports,
  y: number[],
  p: number[],
  validY?: boolean[],
  validP?: boolean[],
): MetricResult {
  return pairCall(exports, y, p, validY, validP, exports.metricSmape.bind(exports), "smape");
}

export function medianAbsoluteError(
  exports: EngineExports,
  y: number[],
  p: number[],
  validY?: boolean[],
  validP?: boolean[],
): MetricResult {
  return pairCall(
    exports,
    y,
    p,
    validY,
    validP,
    exports.metricMedianAe.bind(exports),
    "median_ae",
  );
}

export function maxError(
  exports: EngineExports,
  y: number[],
  p: number[],
  validY?: boolean[],
  validP?: boolean[],
): MetricResult {
  return pairCall(
    exports,
    y,
    p,
    validY,
    validP,
    exports.metricMaxError.bind(exports),
    "max_error",
  );
}

export function msle(
  exports: EngineExports,
  y: number[],
  p: number[],
  validY?: boolean[],
  validP?: boolean[],
): MetricResult {
  try {
    return pairCall(exports, y, p, validY, validP, exports.metricMsle.bind(exports), "msle");
  } catch (e) {
    if (e instanceof MetricKernelError && e.code === ERR_DOMAIN_CODE) {
      // scikit-learn ≥ 1.5: "… cannot be used when targets contain values less than or equal to -1."
      throw new MetricKernelError(e.code, "msle (targets or predictions contain values ≤ −1)");
    }
    throw e;
  }
}

export function explainedVariance(
  exports: EngineExports,
  y: number[],
  p: number[],
  validY?: boolean[],
  validP?: boolean[],
): MetricResult {
  return pairCall(
    exports,
    y,
    p,
    validY,
    validP,
    exports.metricExplainedVariance.bind(exports),
    "explained_variance",
  );
}

export function maseFromMae(
  exports: EngineExports,
  maeValue: number,
  scale: number,
): number {
  const out = alloc(exports, 8);
  const rc = exports.metricMaseFromMae(maeValue, scale, out);
  if (rc === -20) throw new MetricUndefinedError("mase");
  if (rc !== 0) throw new MetricKernelError(rc, "mase");
  return readF64(exports, out, 1)[0]!;
}

export interface ConfusionBinary {
  tn: number;
  fp: number;
  fn: number;
  tp: number;
}

export function binaryConfusion(
  exports: EngineExports,
  y01: number[],
  pred01: number[],
): ConfusionBinary {
  if (y01.length !== pred01.length) throw new Error("length mismatch");
  const n = y01.length;
  const yPtr = alloc(exports, n * 8);
  const pPtr = alloc(exports, n * 8);
  writeF64(exports, yPtr, y01);
  writeF64(exports, pPtr, pred01);
  const out = alloc(exports, 32);
  const rc = exports.metricBinaryConfusion(yPtr, pPtr, n, out);
  if (rc !== 0) throw new MetricKernelError(rc, "binary_confusion");
  const v = readF64(exports, out, 4);
  return { tn: v[0]!, fp: v[1]!, fn: v[2]!, tp: v[3]! };
}

export function accuracy(
  exports: EngineExports,
  y: number[],
  pred: number[],
): number {
  if (y.length !== pred.length) throw new Error("length mismatch");
  const n = y.length;
  const yPtr = alloc(exports, n * 8);
  const pPtr = alloc(exports, n * 8);
  writeF64(exports, yPtr, y);
  writeF64(exports, pPtr, pred);
  const out = alloc(exports, 8);
  const rc = exports.metricAccuracy(yPtr, pPtr, n, out);
  if (rc !== 0) throw new MetricKernelError(rc, "accuracy");
  return readF64(exports, out, 1)[0]!;
}

/** Factory zero-division: undefined (throws). Pass fillZero=true to return 0. */
export function precisionFromCounts(
  exports: EngineExports,
  tp: number,
  fp: number,
  fillZero = false,
): number {
  const out = alloc(exports, 8);
  const rc = exports.metricPrecisionFromCounts(tp, fp, fillZero ? 1 : 0, out);
  if (rc === -20) throw new MetricUndefinedError("precision");
  if (rc !== 0) throw new MetricKernelError(rc, "precision");
  return readF64(exports, out, 1)[0]!;
}

export function recallFromCounts(
  exports: EngineExports,
  tp: number,
  fn: number,
  fillZero = false,
): number {
  const out = alloc(exports, 8);
  const rc = exports.metricRecallFromCounts(tp, fn, fillZero ? 1 : 0, out);
  if (rc === -20) throw new MetricUndefinedError("recall");
  if (rc !== 0) throw new MetricKernelError(rc, "recall");
  return readF64(exports, out, 1)[0]!;
}

export function fBetaFromPR(
  exports: EngineExports,
  precision: number,
  recall: number,
  beta = 1,
  fillZero = false,
): number {
  const out = alloc(exports, 8);
  const rc = exports.metricFBetaFromPR(
    precision,
    recall,
    beta,
    fillZero ? 1 : 0,
    out,
  );
  if (rc === -20) throw new MetricUndefinedError("fbeta");
  if (rc !== 0) throw new MetricKernelError(rc, "fbeta");
  return readF64(exports, out, 1)[0]!;
}

/**
 * MCC with scikit-learn's convention: 0 when the denominator is 0.
 * `undefinedDenominator` keeps that fact as metadata.
 */
export function mccFromCountsDetailed(
  exports: EngineExports,
  c: ConfusionBinary,
): { value: number; undefinedDenominator: boolean } {
  const out = alloc(exports, 8);
  const rc = exports.metricMccFromCounts(c.tn, c.fp, c.fn, c.tp, out);
  if (rc !== 0 && rc !== -20) throw new MetricKernelError(rc, "mcc");
  return { value: readF64(exports, out, 1)[0]!, undefinedDenominator: rc === -20 };
}

export function mccFromCounts(exports: EngineExports, c: ConfusionBinary): number {
  return mccFromCountsDetailed(exports, c).value;
}

export function cohenKappaFromCounts(
  exports: EngineExports,
  c: ConfusionBinary,
): number {
  const out = alloc(exports, 8);
  const rc = exports.metricCohenKappaFromCounts(c.tn, c.fp, c.fn, c.tp, out);
  if (rc === -20) throw new MetricUndefinedError("cohen_kappa");
  if (rc !== 0) throw new MetricKernelError(rc, "cohen_kappa");
  return readF64(exports, out, 1)[0]!;
}

export function jaccardFromCounts(
  exports: EngineExports,
  c: ConfusionBinary,
  fillZero = false,
): number {
  const out = alloc(exports, 8);
  const rc = exports.metricJaccardFromCounts(
    c.tp,
    c.fp,
    c.fn,
    fillZero ? 1 : 0,
    out,
  );
  if (rc === -20) throw new MetricUndefinedError("jaccard");
  if (rc !== 0) throw new MetricKernelError(rc, "jaccard");
  return readF64(exports, out, 1)[0]!;
}

export function balancedAccuracyFromCounts(
  exports: EngineExports,
  c: ConfusionBinary,
  fillZero = false,
): number {
  const out = alloc(exports, 8);
  const rc = exports.metricBalancedAccuracyFromCounts(
    c.tn,
    c.fp,
    c.fn,
    c.tp,
    fillZero ? 1 : 0,
    out,
  );
  if (rc === -20) throw new MetricUndefinedError("balanced_accuracy");
  if (rc !== 0) throw new MetricKernelError(rc, "balanced_accuracy");
  return readF64(exports, out, 1)[0]!;
}

export function logLossBinary(
  exports: EngineExports,
  y01: number[],
  probs: number[],
): number {
  if (y01.length !== probs.length) throw new Error("length mismatch");
  const n = y01.length;
  const yPtr = alloc(exports, n * 8);
  const pPtr = alloc(exports, n * 8);
  writeF64(exports, yPtr, y01);
  writeF64(exports, pPtr, probs);
  const out = alloc(exports, 8);
  const rc = exports.metricLogLossBinary(yPtr, pPtr, n, out);
  if (rc !== 0) throw new MetricKernelError(rc, "log_loss");
  return readF64(exports, out, 1)[0]!;
}

export function brierScore(
  exports: EngineExports,
  y01: number[],
  probs: number[],
): number {
  if (y01.length !== probs.length) throw new Error("length mismatch");
  const n = y01.length;
  const yPtr = alloc(exports, n * 8);
  const pPtr = alloc(exports, n * 8);
  writeF64(exports, yPtr, y01);
  writeF64(exports, pPtr, probs);
  const out = alloc(exports, 8);
  const rc = exports.metricBrier(yPtr, pPtr, n, out);
  if (rc !== 0) throw new MetricKernelError(rc, "brier");
  return readF64(exports, out, 1)[0]!;
}

export function rocAucBinary(
  exports: EngineExports,
  y01: number[],
  scores: number[],
): number {
  if (y01.length !== scores.length) throw new Error("length mismatch");
  const n = y01.length;
  const yPtr = alloc(exports, n * 8);
  const sPtr = alloc(exports, n * 8);
  writeF64(exports, yPtr, y01);
  writeF64(exports, sPtr, scores);
  const scratch = alloc(exports, n * 4 + 64);
  const out = alloc(exports, 8);
  const rc = exports.metricRocAucBinary(yPtr, sPtr, n, scratch, out);
  if (rc === -20) throw new MetricUndefinedError("roc_auc");
  if (rc !== 0) throw new MetricKernelError(rc, "roc_auc");
  return readF64(exports, out, 1)[0]!;
}

export function averagePrecisionBinary(
  exports: EngineExports,
  y01: number[],
  scores: number[],
): number {
  if (y01.length !== scores.length) throw new Error("length mismatch");
  const n = y01.length;
  const yPtr = alloc(exports, n * 8);
  const sPtr = alloc(exports, n * 8);
  writeF64(exports, yPtr, y01);
  writeF64(exports, sPtr, scores);
  const scratch = alloc(exports, n * 4 + 64);
  const out = alloc(exports, 8);
  const rc = exports.metricAveragePrecisionBinary(yPtr, sPtr, n, scratch, out);
  if (rc === -20) throw new MetricUndefinedError("average_precision");
  if (rc !== 0) throw new MetricKernelError(rc, "average_precision");
  return readF64(exports, out, 1)[0]!;
}

export function logLossMulticlass(
  exports: EngineExports,
  yClassIds: number[],
  probsRowMajor: number[],
  nClasses: number,
): number {
  const n = yClassIds.length;
  if (probsRowMajor.length !== n * nClasses) throw new Error("probs shape");
  const yPtr = alloc(exports, n * 4);
  writeI32(exports, yPtr, yClassIds);
  // Mutable copy for clip/renorm inside Wasm
  const pPtr = alloc(exports, probsRowMajor.length * 8);
  writeF64(exports, pPtr, probsRowMajor);
  const out = alloc(exports, 8);
  const rc = exports.metricLogLossMulticlass(yPtr, pPtr, n, nClasses, out);
  if (rc !== 0) throw new MetricKernelError(rc, "log_loss_multiclass");
  return readF64(exports, out, 1)[0]!;
}

export function multiclassConfusion(
  exports: EngineExports,
  y: number[],
  pred: number[],
  nClasses: number,
): number[] {
  if (y.length !== pred.length) throw new Error("length mismatch");
  const n = y.length;
  const yPtr = alloc(exports, n * 8);
  const pPtr = alloc(exports, n * 8);
  writeF64(exports, yPtr, y);
  writeF64(exports, pPtr, pred);
  const out = alloc(exports, nClasses * nClasses * 8);
  const rc = exports.metricMulticlassConfusion(yPtr, pPtr, n, nClasses, out);
  if (rc !== 0) throw new MetricKernelError(rc, "multiclass_confusion");
  return Array.from(readF64(exports, out, nClasses * nClasses));
}
