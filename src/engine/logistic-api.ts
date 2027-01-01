/**
 * Host wrappers for Wasm Logistic Regression.
 * Solver: L-BFGS (binary, multinomial, and one-vs-rest).
 * lbfgs+ovr n>2: K× binary L-BFGS (sklearn OneVsRestClassifier + LogisticRegression(lbfgs)).
 * No JS numerical fallback.
 */

import type { EngineExports } from "./types";
import { expandTreeSampleWeights } from "./cart-api";
import { alloc, readF64, writeF64 } from "./memory";

export class LogisticError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(`Wasm Logistic ${label} failed with code ${code}`);
    this.name = "LogisticError";
  }
}

export type LogisticMultiClass = "ovr" | "multinomial";

/**
 * Factory defaults = scikit-learn LogisticRegression defaults (solver lbfgs; multinomial loss for more than two
 * classes), except tol and maxIter (1e-4 and 100 there): the optimum itself, for a few iterations more.
 */
export const FACTORY_LOGISTIC = {
  C: 1.0,
  penalty: "l2" as const,
  multiClass: "multinomial" as LogisticMultiClass,
  fitIntercept: true,
  tol: 1e-8,
  maxIter: 1000,
  seed: 0n,
} as const;

/** Wasm return code for "max iterations reached before convergence". */
const ERR_CONVERGENCE = -5;

export interface LogisticFitResult {
  coef: number[];
  intercept: number[];
  nFeatures: number;
  nClasses: number;
  nIter: number;
  binary: boolean;
  multiClass: LogisticMultiClass;
  /** False when L-BFGS stopped at maxIter without meeting tol (sklearn ConvergenceWarning). */
  converged: boolean;
}

function checkRc(rc: number, label: string): boolean {
  if (rc === 0) return true;
  if (rc === ERR_CONVERGENCE) return false;
  throw new LogisticError(rc, label);
}

export type LogisticPenalty = "l2" | "none" | "l1" | "elasticnet";

/**
 * The columns as the solver reads them: centred (with an intercept), then divided by a power of two near their spread
 * (or near what the L2 penalty makes of it). The problem and its optimum are the same, and the solver reaches this
 * optimum whatever the units: with columns near 5,000 ± 1 or up to 1e7, L-BFGS on the raw numbers stops before it.
 */
function sameSize(X: readonly number[], m: number, n: number, centre: boolean, l2: number): { Z: number[]; mean: number[]; unit: number[] } {
  const Z = new Array<number>(X.length).fill(0);
  const mean = new Array<number>(n).fill(0);
  const unit = new Array<number>(n).fill(1);
  for (let j = 0; j < n; j++) {
    let mu = 0;
    let top = 0;
    let spread = 0;
    if (centre) for (let i = 0; i < m; i++) mu += X[i * n + j]! / m;
    for (let i = 0; i < m; i++) top = Math.max(top, Math.abs(X[i * n + j]! - mu));
    // Constant (to the last digits): the intercept says it, the coefficient stays 0.
    if (top <= Math.abs(mu) * 2 ** -45) continue;
    for (let i = 0; i < m; i++) spread += ((X[i * n + j]! - mu) / top) ** 2 / m;
    const u = 2 ** -Math.max(-1000, Math.round(Math.log2(Math.hypot(top * Math.sqrt(spread), 2 * Math.sqrt(l2)))));
    mean[j] = mu;
    unit[j] = u;
    for (let i = 0; i < m; i++) Z[i * n + j] = (X[i * n + j]! - mu) * u;
  }
  return { Z, mean, unit };
}

export function fitLogistic(
  exports: EngineExports,
  X: number[],
  y: number[],
  nFeatures: number,
  nClasses: number,
  options: {
    C?: number;
    fitIntercept?: boolean;
    tol?: number;
    maxIter?: number;
    multiClass?: LogisticMultiClass;
    /** l2 / none: L-BFGS. l1 / elasticnet: accelerated proximal gradient (same objective as sklearn saga). */
    penalty?: LogisticPenalty;
    l1Ratio?: number;
    /** Iteration limit of the proximal solver (l1 / elasticnet). */
    maxIterProx?: number;
    sampleWeights?: number[];
    classWeight?: Record<number, number> | "balanced";
  } = {},
): LogisticFitResult {
  const m = X.length / nFeatures;
  if (!Number.isInteger(m) || m !== y.length) throw new Error("X/y shape");
  if (nClasses < 2) throw new Error("nClasses >= 2");
  const penalty = options.penalty ?? "l2";
  const C = penalty === "none" ? Infinity : (options.C ?? FACTORY_LOGISTIC.C);
  const fitIntercept = options.fitIntercept ?? FACTORY_LOGISTIC.fitIntercept;
  const tol = options.tol ?? FACTORY_LOGISTIC.tol;
  const maxIter = options.maxIter ?? FACTORY_LOGISTIC.maxIter;
  const l1Ratio = penalty === "l1" ? 1 : penalty === "elasticnet" ? (options.l1Ratio ?? 0.5) : 0;
  const prox = penalty === "l1" || penalty === "elasticnet";
  const maxIterProx = options.maxIterProx ?? 10000;
  let multiClass = options.multiClass ?? FACTORY_LOGISTIC.multiClass;
  // Binary: multinomial ≡ binomial (single coefficient vector).
  if (nClasses === 2) multiClass = "ovr";
  const dim = fitIntercept ? nFeatures + 1 : nFeatures;

  const xPtr = alloc(exports, X.length * 8);
  const yPtr = alloc(exports, y.length * 8);
  writeF64(exports, yPtr, y);
  const outNIter = alloc(exports, 8);

  const weights = expandTreeSampleWeights(y, nClasses, options.sampleWeights, options.classWeight);
  const wPtr = weights ? alloc(exports, m * 8) : 0;
  const weigh = (w: readonly number[]) => {
    writeF64(exports, wPtr, w);
    const rc = exports.logisticSetWeights(wPtr, m);
    if (rc !== 0) throw new LogisticError(rc, "logisticSetWeights (weights must be ≥ 0 with a positive sum)");
  };
  if (weights) weigh(weights);
  const { Z, mean, unit } = sameSize(X, m, nFeatures, fitIntercept, (1 - l1Ratio) / (C * (weights ? weights.reduce((a, w) => a + w, 0) : m)));
  writeF64(exports, xPtr, Z);
  const uPtr = alloc(exports, nFeatures * 8);
  writeF64(exports, uPtr, unit);
  exports.logisticSetUnits(uPtr);
  /** Coefficients and intercept in the units of the data. */
  const back = (v: ArrayLike<number>, b: number): { coef: number[]; b: number } => {
    const coef = Array.from(v, (c, j) => c * unit[j]!);
    return { coef, b: fitIntercept ? coef.reduce((a, c, j) => a - c * mean[j]!, b) : 0 };
  };
  try {
    /** One binary problem with targets at yBin (0/1): coefficients and intercept. */
    const binary = (yBin: number): { coef: number[]; b: number; converged: boolean; nIter: number } => {
      if (prox) {
        const theta = alloc(exports, dim * 8);
        writeF64(exports, theta, new Array<number>(dim).fill(0));
        const rc = exports.logisticFitProx(xPtr, yBin, m, nFeatures, 2, 0, C, l1Ratio, fitIntercept ? 1 : 0, tol, maxIterProx, theta, alloc(exports, (6 * dim + m * 2 + 8) * 8), outNIter);
        const t = Array.from(readF64(exports, theta, dim));
        return { ...back(t.slice(0, nFeatures), t[nFeatures] ?? 0), converged: checkRc(rc, "logisticFitProx"), nIter: readF64(exports, outNIter, 1)[0]! };
      }
      const coef = alloc(exports, nFeatures * 8);
      const intercept = alloc(exports, 8);
      const work = exports.lbfgsWorkspaceBytes(dim);
      const scratch = alloc(exports, (dim + work / 8 + 8) * 8);
      const rc = exports.logisticFitBinaryLbfgs(xPtr, yBin, m, nFeatures, C, fitIntercept ? 1 : 0, tol, maxIter, coef, intercept, scratch, outNIter);
      return { ...back(readF64(exports, coef, nFeatures), readF64(exports, intercept, 1)[0]!), converged: checkRc(rc, "logisticFitBinaryLbfgs"), nIter: readF64(exports, outNIter, 1)[0]! };
    };

    if (nClasses === 2) {
      const r = binary(yPtr);
      return { coef: r.coef, intercept: [r.b], nFeatures, nClasses: 2, nIter: r.nIter, binary: true, multiClass: "ovr", converged: r.converged };
    }

    if (multiClass === "multinomial") {
      const coefOut: number[] = new Array<number>(nClasses * nFeatures);
      const inter: number[] = new Array<number>(nClasses).fill(0);
      const thetaDim = nClasses * dim;
      let rc: number;
      if (prox) {
        const theta = alloc(exports, thetaDim * 8);
        writeF64(exports, theta, new Array<number>(thetaDim).fill(0));
        rc = exports.logisticFitProx(xPtr, yPtr, m, nFeatures, nClasses, 1, C, l1Ratio, fitIntercept ? 1 : 0, tol, maxIterProx, theta, alloc(exports, (6 * thetaDim + m * nClasses + 8) * 8), outNIter);
        const t = readF64(exports, theta, thetaDim);
        for (let k = 0; k < nClasses; k++) {
          for (let j = 0; j < nFeatures; j++) coefOut[k * nFeatures + j] = t[j * nClasses + k]!;
          if (fitIntercept) inter[k] = t[nFeatures * nClasses + k]!;
        }
      } else {
        const cPtr = alloc(exports, nClasses * nFeatures * 8);
        const iPtr = alloc(exports, nClasses * 8);
        const work = exports.lbfgsWorkspaceBytes(thetaDim);
        const scratch = alloc(exports, (thetaDim + work / 8 + m * nClasses + 16) * 8);
        rc = exports.logisticFitMultinomialLbfgs(xPtr, yPtr, m, nFeatures, nClasses, C, fitIntercept ? 1 : 0, tol, maxIter, cPtr, iPtr, scratch, outNIter);
        readF64(exports, cPtr, nClasses * nFeatures).forEach((v, i) => (coefOut[i] = v));
        readF64(exports, iPtr, nClasses).forEach((v, i) => (inter[i] = v));
      }
      for (let k = 0; k < nClasses; k++) {
        const r = back(coefOut.slice(k * nFeatures, (k + 1) * nFeatures), inter[k]!);
        r.coef.forEach((v, j) => (coefOut[k * nFeatures + j] = v));
        inter[k] = r.b;
      }
      // One number added to every intercept changes nothing: their sum is 0, as in scikit-learn.
      const middle = inter.reduce((a, b) => a + b, 0) / nClasses;
      inter.forEach((b, k) => (inter[k] = b - middle));
      const converged = checkRc(rc, prox ? "logisticFitProx" : "logisticFitMultinomialLbfgs");
      return { coef: coefOut, intercept: inter, nFeatures, nClasses, nIter: readF64(exports, outNIter, 1)[0]!, binary: false, multiClass: "multinomial", converged };
    }

    // One-vs-rest multiclass: ≡ sklearn OneVsRestClassifier(LogisticRegression(...)).
    const yBinary = alloc(exports, m * 8);
    const packed = new Array<number>(nClasses * nFeatures).fill(0);
    const inter: number[] = [];
    let maxNIter = 0;
    let converged = true;
    for (let k = 0; k < nClasses; k++) {
      const mine = y.map((v) => (v === k ? 1 : 0));
      writeF64(exports, yBinary, mine);
      // "balanced": each of these problems has two classes, one against the others.
      if (options.classWeight === "balanced") weigh(expandTreeSampleWeights(mine, 2, options.sampleWeights, "balanced")!);
      const r = binary(yBinary);
      if (!r.converged) converged = false;
      if (r.nIter > maxNIter) maxNIter = r.nIter;
      for (let j = 0; j < nFeatures; j++) packed[k * nFeatures + j] = r.coef[j]!;
      inter.push(r.b);
    }
    return { coef: packed, intercept: inter, nFeatures, nClasses, nIter: maxNIter, binary: false, multiClass: "ovr", converged };
  } finally {
    exports.logisticSetUnits(0);
    if (weights) exports.logisticSetWeights(0, m);
  }
}

export function predictLogistic(
  exports: EngineExports,
  X: number[],
  fit: LogisticFitResult,
): { predictions: number[]; proba: number[] } {
  const m = X.length / fit.nFeatures;
  if (!Number.isInteger(m)) throw new Error("X shape");
  const xPtr = alloc(exports, Math.max(X.length, 1) * 8);
  if (X.length) writeF64(exports, xPtr, X);
  const outPred = alloc(exports, Math.max(m, 1) * 8);

  if (fit.binary) {
    const coef = alloc(exports, fit.nFeatures * 8);
    writeF64(exports, coef, fit.coef);
    const outProba = alloc(exports, Math.max(m, 1) * 8);
    const rc = exports.logisticPredictBinary(
      xPtr,
      m,
      fit.nFeatures,
      coef,
      fit.intercept[0]!,
      outPred,
      outProba,
    );
    if (rc !== 0) throw new LogisticError(rc, "logisticPredictBinary");
    const p1 = Array.from(readF64(exports, outProba, m));
    const proba: number[] = [];
    for (let i = 0; i < m; i++) {
      proba.push(1 - p1[i]!, p1[i]!);
    }
    return {
      predictions: Array.from(readF64(exports, outPred, m)),
      proba,
    };
  }

  const coef = alloc(exports, fit.coef.length * 8);
  writeF64(exports, coef, fit.coef);
  const intercepts = alloc(exports, fit.intercept.length * 8);
  writeF64(exports, intercepts, fit.intercept);
  const outProba = alloc(exports, Math.max(m * fit.nClasses, 1) * 8);

  if (fit.multiClass === "multinomial") {
    const rc = exports.logisticPredictMultinomial(
      xPtr,
      m,
      fit.nFeatures,
      fit.nClasses,
      coef,
      intercepts,
      outPred,
      outProba,
    );
    if (rc !== 0) throw new LogisticError(rc, "logisticPredictMultinomial");
  } else {
    const rc = exports.logisticPredictOvr(
      xPtr,
      m,
      fit.nFeatures,
      fit.nClasses,
      coef,
      intercepts,
      outPred,
      outProba,
    );
    // Kernel normalises one-vs-rest probabilities per row (sklearn
    // OneVsRestClassifier.predict_proba).
    if (rc !== 0) throw new LogisticError(rc, "logisticPredictOvr");
  }
  return {
    predictions: Array.from(readF64(exports, outPred, m)),
    proba: Array.from(readF64(exports, outProba, m * fit.nClasses)),
  };
}
