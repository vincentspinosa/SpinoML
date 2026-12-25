/**
 * Host wrappers for Wasm Gaussian Naive Bayes (A-NB).
 */

import type { EngineExports } from "./types";
import { alloc, readF64, writeF64 } from "./memory";

export class GnbError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(`Wasm GNB ${label} failed with code ${code}`);
    this.name = "GnbError";
  }
}

export const FACTORY_GNB = {
  varSmoothing: 1e-9,
  priors: null as number[] | null,
} as const;

export interface GnbFitResult {
  theta: number[]; // nClasses * nFeatures
  variance: number[];
  classCount: number[];
  priors: number[];
  nClasses: number;
  nFeatures: number;
}

export function fitGaussianNb(
  exports: EngineExports,
  X: number[],
  yClassIds: number[],
  nFeatures: number,
  nClasses: number,
  options: {
    varSmoothing?: number;
    priors?: number[] | null;
    sampleWeights?: number[];
  } = {},
): GnbFitResult {
  const m = yClassIds.length;
  if (X.length !== m * nFeatures) throw new Error("X shape");
  const xPtr = alloc(exports, X.length * 8);
  const yPtr = alloc(exports, m * 8);
  writeF64(exports, xPtr, X);
  writeF64(exports, yPtr, yClassIds);
  let wPtr = 0;
  if (options.sampleWeights) {
    if (options.sampleWeights.length !== m) throw new Error("weights length");
    wPtr = alloc(exports, m * 8);
    writeF64(exports, wPtr, options.sampleWeights);
  }
  let priorPtr = 0;
  if (options.priors) {
    if (options.priors.length !== nClasses) throw new Error("priors length");
    priorPtr = alloc(exports, nClasses * 8);
    writeF64(exports, priorPtr, options.priors);
  }
  const theta = alloc(exports, nClasses * nFeatures * 8);
  const variance = alloc(exports, nClasses * nFeatures * 8);
  const classCount = alloc(exports, nClasses * 8);
  const priors = alloc(exports, nClasses * 8);
  const rc = exports.gnbFit(
    xPtr,
    yPtr,
    m,
    nFeatures,
    nClasses,
    wPtr,
    priorPtr,
    options.varSmoothing ?? FACTORY_GNB.varSmoothing,
    theta,
    variance,
    classCount,
    priors,
  );
  if (rc !== 0) throw new GnbError(rc, "fit");
  return {
    theta: Array.from(readF64(exports, theta, nClasses * nFeatures)),
    variance: Array.from(readF64(exports, variance, nClasses * nFeatures)),
    classCount: Array.from(readF64(exports, classCount, nClasses)),
    priors: Array.from(readF64(exports, priors, nClasses)),
    nClasses,
    nFeatures,
  };
}

export function predictGaussianNb(
  exports: EngineExports,
  X: number[],
  fit: GnbFitResult,
): { pred: number[]; probabilities: number[] } {
  const m = X.length / fit.nFeatures;
  if (!Number.isInteger(m)) throw new Error("X shape");
  const xPtr = alloc(exports, X.length * 8);
  const theta = alloc(exports, fit.theta.length * 8);
  const variance = alloc(exports, fit.variance.length * 8);
  const priors = alloc(exports, fit.priors.length * 8);
  writeF64(exports, xPtr, X);
  writeF64(exports, theta, fit.theta);
  writeF64(exports, variance, fit.variance);
  writeF64(exports, priors, fit.priors);
  const scratch = alloc(exports, fit.nClasses * 8);
  const outPred = alloc(exports, m * 8);
  const outProbs = alloc(exports, m * fit.nClasses * 8);
  const rc = exports.gnbPredict(
    xPtr,
    m,
    fit.nFeatures,
    fit.nClasses,
    theta,
    variance,
    priors,
    scratch,
    outPred,
    outProbs,
  );
  if (rc !== 0) throw new GnbError(rc, "predict");
  return {
    pred: Array.from(readF64(exports, outPred, m)),
    probabilities: Array.from(readF64(exports, outProbs, m * fit.nClasses)),
  };
}
