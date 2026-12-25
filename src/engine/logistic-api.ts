/**
 * Host wrappers for Wasm Logistic Regression (A-LO).
 * Solver: L-BFGS (binary, multinomial, and one-vs-rest).
 * lbfgs+ovr n>2: K× binary L-BFGS (sklearn OneVsRestClassifier + LogisticRegression(lbfgs)).
 * No JS numerical fallback.
 */

import type { EngineExports } from "./types";
import { expandTreeSampleWeights } from "./cart-api";
import { alloc, readF64, writeF64 } from "./memory";
import { pow2ScaleOf } from "./linear-api";

export class LogisticError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(`Wasm Logistic ${label} failed with code ${code}`);
    this.name = "LogisticError";
  }
}

export type LogisticSolver = "lbfgs";
export type LogisticMultiClass = "ovr" | "multinomial";

/**
 * Factory defaults = scikit-learn LogisticRegression defaults
 * (solver lbfgs; multinomial loss for more than two classes).
 * The Newton–Cholesky solver was removed: it minimised the same convex
 * objective, so L-BFGS gives the same model at convergence.
 */
export const FACTORY_LOGISTIC = {
  C: 1.0,
  penalty: "l2" as const,
  solver: "lbfgs" as LogisticSolver,
  multiClass: "multinomial" as LogisticMultiClass,
  fitIntercept: true,
  tol: 1e-4,
  maxIter: 100,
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
  solver: LogisticSolver;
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
 * Large values (|x| above 1e100): the L2 (or unpenalised) problem is solved on
 * X / s with C·s², an exact power-of-two scaling of the same objective (pow2ScaleOf), and the coefficients
 * are scaled back; otherwise the products w·x overflow or underflow. L1 / elastic net are solved unscaled
 * (their two penalty terms scale differently).
 */
export function fitLogistic(
  exports: EngineExports,
  X: number[],
  y: number[],
  nFeatures: number,
  nClasses: number,
  options: Parameters<typeof fitLogisticRaw>[5] = {},
): LogisticFitResult {
  const penalty = options.penalty ?? "l2";
  // Only large values are scaled: for tiny ones C·s² would shrink the loss (and the intercept's gradient)
  // below the solver's tolerance, while the unscaled problem is well posed (products w·x do not overflow).
  const s0 = penalty === "l1" || penalty === "elasticnet" ? 1 : pow2ScaleOf(X);
  const s = s0 > 1 ? s0 : 1;
  if (s === 1) return fitLogisticRaw(exports, X, y, nFeatures, nClasses, options);
  const C = penalty === "none" ? Infinity : (options.C ?? FACTORY_LOGISTIC.C);
  const r = fitLogisticRaw(exports, X.map((v) => v / s), y, nFeatures, nClasses, { ...options, C: Math.min(C * s * s, Number.MAX_VALUE) });
  return { ...r, coef: r.coef.map((c) => c / s) };
}

function fitLogisticRaw(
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
    solver?: LogisticSolver;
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
  const solver: LogisticSolver = "lbfgs";
  if (options.solver !== undefined && options.solver !== "lbfgs") {
    throw new Error(`Unknown logistic solver: ${String(options.solver)}`);
  }
  let multiClass = options.multiClass ?? FACTORY_LOGISTIC.multiClass;
  // Binary: multinomial ≡ binomial (single coefficient vector).
  if (nClasses === 2) multiClass = "ovr";
  const dim = fitIntercept ? nFeatures + 1 : nFeatures;

  const xPtr = alloc(exports, X.length * 8);
  const yPtr = alloc(exports, y.length * 8);
  writeF64(exports, xPtr, X);
  writeF64(exports, yPtr, y);
  const outNIter = alloc(exports, 8);

  const weights = expandTreeSampleWeights(y, nClasses, options.sampleWeights, options.classWeight);
  if (weights) {
    const wPtr = alloc(exports, m * 8);
    writeF64(exports, wPtr, weights);
    const rc = exports.logisticSetWeights(wPtr, m);
    if (rc !== 0) throw new LogisticError(rc, "logisticSetWeights (weights must be ≥ 0 with a positive sum)");
  }
  try {
    /** One binary problem with targets at yBin (0/1): coefficients and intercept. */
    const binary = (yBin: number): { coef: number[]; b: number; converged: boolean; nIter: number } => {
      if (prox) {
        const theta = alloc(exports, dim * 8);
        writeF64(exports, theta, new Array<number>(dim).fill(0));
        const rc = exports.logisticFitProx(xPtr, yBin, m, nFeatures, 2, 0, C, l1Ratio, fitIntercept ? 1 : 0, tol, maxIterProx, theta, alloc(exports, (6 * dim + m * 2 + 8) * 8), outNIter);
        const t = Array.from(readF64(exports, theta, dim));
        return { coef: t.slice(0, nFeatures), b: fitIntercept ? t[nFeatures]! : 0, converged: checkRc(rc, "logisticFitProx"), nIter: readF64(exports, outNIter, 1)[0]! };
      }
      const coef = alloc(exports, nFeatures * 8);
      const intercept = alloc(exports, 8);
      const work = exports.lbfgsWorkspaceBytes(dim);
      const scratch = alloc(exports, (dim + work / 8 + 8) * 8);
      const rc = exports.logisticFitBinaryLbfgs(xPtr, yBin, m, nFeatures, C, fitIntercept ? 1 : 0, tol, maxIter, coef, intercept, scratch, outNIter);
      return { coef: Array.from(readF64(exports, coef, nFeatures)), b: readF64(exports, intercept, 1)[0]!, converged: checkRc(rc, "logisticFitBinaryLbfgs"), nIter: readF64(exports, outNIter, 1)[0]! };
    };

    if (nClasses === 2) {
      const r = binary(yPtr);
      return { coef: r.coef, intercept: [r.b], nFeatures, nClasses: 2, nIter: r.nIter, binary: true, solver, multiClass: "ovr", converged: r.converged };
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
        coefOut.splice(0, coefOut.length, ...readF64(exports, cPtr, nClasses * nFeatures));
        inter.splice(0, inter.length, ...readF64(exports, iPtr, nClasses));
      }
      const converged = checkRc(rc, prox ? "logisticFitProx" : "logisticFitMultinomialLbfgs");
      return { coef: coefOut, intercept: inter, nFeatures, nClasses, nIter: readF64(exports, outNIter, 1)[0]!, binary: false, solver, multiClass: "multinomial", converged };
    }

    // One-vs-rest multiclass: ≡ sklearn OneVsRestClassifier(LogisticRegression(...)).
    const yBinary = alloc(exports, m * 8);
    const packed = new Array<number>(nClasses * nFeatures).fill(0);
    const inter: number[] = [];
    let maxNIter = 0;
    let converged = true;
    for (let k = 0; k < nClasses; k++) {
      writeF64(exports, yBinary, y.map((v) => (v === k ? 1 : 0)));
      const r = binary(yBinary);
      if (!r.converged) converged = false;
      if (r.nIter > maxNIter) maxNIter = r.nIter;
      for (let j = 0; j < nFeatures; j++) packed[k * nFeatures + j] = r.coef[j]!;
      inter.push(r.b);
    }
    return { coef: packed, intercept: inter, nFeatures, nClasses, nIter: maxNIter, binary: false, solver, multiClass: "ovr", converged };
  } finally {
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
