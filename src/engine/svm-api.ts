/**
 * Host wrappers for Wasm linear SVC / SVR (LIBLINEAR dual CD).
 * No JS numerical fallback.
 */

import type { EngineExports } from "./types";
import { alloc, readF64, writeF64 } from "./memory";
import { seedPrng, selectStream } from "./api";

export class SvmError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(`Wasm SVM ${label} failed with code ${code}`);
    this.name = "SvmError";
  }
}

/** Match engines/assembly/svm.ts SVC_LOSS_* */
export const SVC_LOSS_HINGE = 0;
export const SVC_LOSS_SQUARED_HINGE = 1;

export const FACTORY_SVC = {
  C: 1.0,
  kernel: "linear" as const,
  loss: "squared_hinge" as const,
  solver: "liblinear-dual-cd" as const,
  multiClass: "ovr" as const,
  fitIntercept: true,
  tol: 1e-4,
  maxIter: 1000,
  seed: 0n,
} as const;

export const FACTORY_SVR = {
  C: 1.0,
  kernel: "linear" as const,
  loss: "epsilon_insensitive" as const,
  solver: "liblinear-dual-cd" as const,
  epsilon: 0.0,
  fitIntercept: true,
  tol: 1e-4,
  maxIter: 1000,
  seed: 0n,
} as const;

export interface SvcFitResult {
  /** false when the solver hit max_iter (ERR_CONVERGENCE) — sklearn ConvergenceWarning. */
  converged: boolean;
  coef: number[];
  intercept: number[];
  nFeatures: number;
  nClasses: number;
  nIter: number;
  binary: boolean;
  classes: number[];
}

export interface SvrFitResult {
  /** false when the solver hit max_iter (ERR_CONVERGENCE) — sklearn ConvergenceWarning. */
  converged: boolean;
  coef: number[];
  intercept: number;
  nFeatures: number;
  nIter: number;
}

function lossId(loss: "hinge" | "squared_hinge"): number {
  return loss === "hinge" ? SVC_LOSS_HINGE : SVC_LOSS_SQUARED_HINGE;
}

function svcScratchBytes(m: number, n: number, fitIntercept: boolean): number {
  const wDim = fitIntercept ? n + 1 : n;
  // alpha[m] + QD[m] + w[wDim] + index[m i32]
  return (2 * m + wDim) * 8 + m * 4;
}

function uniqueSortedClasses(y: number[]): number[] {
  const s = new Set(y.map((v) => Math.trunc(v)));
  return Array.from(s).sort((a, b) => a - b);
}

export function fitSvc(
  exports: EngineExports,
  X: number[],
  y: number[],
  nFeatures: number,
  options: {
    C?: number;
    loss?: "hinge" | "squared_hinge";
    fitIntercept?: boolean;
    tol?: number;
    maxIter?: number;
    seed?: bigint;
  } = {},
): SvcFitResult {
  const m = X.length / nFeatures;
  if (!Number.isInteger(m) || m !== y.length) throw new Error("X/y shape");
  const C = options.C ?? FACTORY_SVC.C;
  const loss = options.loss ?? FACTORY_SVC.loss;
  const fitIntercept = options.fitIntercept ?? FACTORY_SVC.fitIntercept;
  const tol = options.tol ?? FACTORY_SVC.tol;
  const maxIter = options.maxIter ?? FACTORY_SVC.maxIter;
  const seed = options.seed ?? FACTORY_SVC.seed;
  const classes = uniqueSortedClasses(y);
  if (classes.length < 2) throw new Error("nClasses >= 2");

  seedPrng(exports, seed);
  selectStream(exports, "model");

  const xPtr = alloc(exports, X.length * 8);
  writeF64(exports, xPtr, X);
  const outNIter = alloc(exports, 8);
  const lossCode = lossId(loss);

  if (classes.length === 2) {
    const yPm1 = y.map((v) => (Math.trunc(v) === classes[1]! ? 1 : -1));
    const yPtr = alloc(exports, yPm1.length * 8);
    writeF64(exports, yPtr, yPm1);
    const coef = alloc(exports, nFeatures * 8);
    const intercept = alloc(exports, 8);
    const scratch = alloc(exports, svcScratchBytes(m, nFeatures, fitIntercept));
    const rc = exports.svcFitBinary(
      xPtr,
      yPtr,
      m,
      nFeatures,
      C,
      lossCode,
      fitIntercept ? 1 : 0,
      tol,
      maxIter,
      coef,
      intercept,
      scratch,
      outNIter,
    );
    if (rc !== 0 && rc !== -5) throw new SvmError(rc, "svcFitBinary");
    return {
      converged: rc === 0,
      coef: Array.from(readF64(exports, coef, nFeatures)),
      intercept: [readF64(exports, intercept, 1)[0]!],
      nFeatures,
      nClasses: 2,
      nIter: readF64(exports, outNIter, 1)[0]!,
      binary: true,
      classes,
    };
  }

  // Remap labels to 0..K-1 for OVR Wasm
  const classIndex = new Map(classes.map((c, i) => [c, i]));
  const yIdx = y.map((v) => classIndex.get(Math.trunc(v))!);
  const yPtr = alloc(exports, yIdx.length * 8);
  writeF64(exports, yPtr, yIdx);
  const nClasses = classes.length;
  const coefOut = alloc(exports, nClasses * nFeatures * 8);
  const intercepts = alloc(exports, nClasses * 8);
  // yPm1[m] + coefScratch[n] + fitScratch + interTmp + nIterTmp
  const scratchBytes =
    m * 8 +
    nFeatures * 8 +
    svcScratchBytes(m, nFeatures, fitIntercept) +
    16;
  const scratch = alloc(exports, scratchBytes);
  const rc = exports.svcFitOvr(
    xPtr,
    yPtr,
    m,
    nFeatures,
    nClasses,
    C,
    lossCode,
    fitIntercept ? 1 : 0,
    tol,
    maxIter,
    coefOut,
    intercepts,
    scratch,
    outNIter,
  );
  if (rc !== 0 && rc !== -5) throw new SvmError(rc, "svcFitOvr");
  return {
    converged: rc === 0,
    coef: Array.from(readF64(exports, coefOut, nClasses * nFeatures)),
    intercept: Array.from(readF64(exports, intercepts, nClasses)),
    nFeatures,
    nClasses,
    nIter: readF64(exports, outNIter, 1)[0]!,
    binary: false,
    classes,
  };
}

export function predictSvc(
  exports: EngineExports,
  X: number[],
  fit: SvcFitResult,
): { predictions: number[]; scores: number[] } {
  const m = X.length / fit.nFeatures;
  if (!Number.isInteger(m)) throw new Error("X shape");
  const xPtr = alloc(exports, Math.max(X.length, 1) * 8);
  if (X.length) writeF64(exports, xPtr, X);
  const outPred = alloc(exports, Math.max(m, 1) * 8);

  if (fit.binary) {
    const coef = alloc(exports, fit.nFeatures * 8);
    writeF64(exports, coef, fit.coef);
    const outScore = alloc(exports, Math.max(m, 1) * 8);
    const rc = exports.svcPredictBinary(
      xPtr,
      m,
      fit.nFeatures,
      coef,
      fit.intercept[0]!,
      outPred,
      outScore,
    );
    if (rc !== 0) throw new SvmError(rc, "svcPredictBinary");
    const raw = Array.from(readF64(exports, outPred, m));
    // Map 0/1 → original class labels
    return {
      predictions: raw.map((v) => (v >= 0.5 ? fit.classes[1]! : fit.classes[0]!)),
      scores: Array.from(readF64(exports, outScore, m)),
    };
  }

  const coef = alloc(exports, fit.coef.length * 8);
  writeF64(exports, coef, fit.coef);
  const intercepts = alloc(exports, fit.intercept.length * 8);
  writeF64(exports, intercepts, fit.intercept);
  const outScore = alloc(exports, Math.max(m * fit.nClasses, 1) * 8);
  const rc = exports.svcPredictOvr(
    xPtr,
    m,
    fit.nFeatures,
    fit.nClasses,
    coef,
    intercepts,
    outPred,
    outScore,
  );
  if (rc !== 0) throw new SvmError(rc, "svcPredictOvr");
  const idx = Array.from(readF64(exports, outPred, m));
  return {
    predictions: idx.map((i) => fit.classes[Math.trunc(i)]!),
    scores: Array.from(readF64(exports, outScore, m * fit.nClasses)),
  };
}

export function fitSvr(
  exports: EngineExports,
  X: number[],
  y: number[],
  nFeatures: number,
  options: {
    C?: number;
    epsilon?: number;
    fitIntercept?: boolean;
    tol?: number;
    maxIter?: number;
    seed?: bigint;
  } = {},
): SvrFitResult {
  const m = X.length / nFeatures;
  if (!Number.isInteger(m) || m !== y.length) throw new Error("X/y shape");
  const C = options.C ?? FACTORY_SVR.C;
  const epsilon = options.epsilon ?? FACTORY_SVR.epsilon;
  const fitIntercept = options.fitIntercept ?? FACTORY_SVR.fitIntercept;
  const tol = options.tol ?? FACTORY_SVR.tol;
  const maxIter = options.maxIter ?? FACTORY_SVR.maxIter;
  const seed = options.seed ?? FACTORY_SVR.seed;

  seedPrng(exports, seed);
  selectStream(exports, "model");

  const xPtr = alloc(exports, X.length * 8);
  const yPtr = alloc(exports, y.length * 8);
  writeF64(exports, xPtr, X);
  writeF64(exports, yPtr, y);
  const coef = alloc(exports, nFeatures * 8);
  const intercept = alloc(exports, 8);
  const scratch = alloc(exports, svcScratchBytes(m, nFeatures, fitIntercept));
  const outNIter = alloc(exports, 8);
  const rc = exports.svrFit(
    xPtr,
    yPtr,
    m,
    nFeatures,
    C,
    epsilon,
    fitIntercept ? 1 : 0,
    tol,
    maxIter,
    coef,
    intercept,
    scratch,
    outNIter,
  );
  if (rc !== 0 && rc !== -5) throw new SvmError(rc, "svrFit");
  return {
    converged: rc === 0,
    coef: Array.from(readF64(exports, coef, nFeatures)),
    intercept: readF64(exports, intercept, 1)[0]!,
    nFeatures,
    nIter: readF64(exports, outNIter, 1)[0]!,
  };
}

export function predictSvr(
  exports: EngineExports,
  X: number[],
  fit: SvrFitResult,
): number[] {
  const m = X.length / fit.nFeatures;
  if (!Number.isInteger(m)) throw new Error("X shape");
  const xPtr = alloc(exports, Math.max(X.length, 1) * 8);
  if (X.length) writeF64(exports, xPtr, X);
  const coef = alloc(exports, fit.nFeatures * 8);
  writeF64(exports, coef, fit.coef);
  const outPred = alloc(exports, Math.max(m, 1) * 8);
  const rc = exports.svrPredict(
    xPtr,
    m,
    fit.nFeatures,
    coef,
    fit.intercept,
    outPred,
  );
  if (rc !== 0) throw new SvmError(rc, "svrPredict");
  return Array.from(readF64(exports, outPred, m));
}
