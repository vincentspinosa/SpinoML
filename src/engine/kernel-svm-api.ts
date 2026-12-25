/**
 * Host wrappers for Wasm libsvm-compatible kernel SVC / ε-SVR (SMO).
 * Qfloat (float32) Gram cache only inside Wasm SMO — A-SH exception.
 * No JS numerical fallback.
 */

import type { EngineExports } from "./types";
import { alloc, readF64, readI32, writeF64, writeI32 } from "./memory";

/**
 * sklearn `random_state=0` → libsvm `random_seed` via
 * `RandomState(0).randint(np.iinfo('i').max)`.
 */
export const SKLEARN_LIBSVM_SEED_RANDOM_STATE_0 = 209652396;

/** Clip used by libsvm predict_probability. */
const PLATT_MIN_PROB = 1e-7;

export class KernelSvmError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(`Wasm kernel-SVM ${label} failed with code ${code}`);
    this.name = "KernelSvmError";
  }
}

export type KernelName = "linear" | "poly" | "rbf" | "sigmoid";

/** Match engines/assembly/smo.ts KERNEL_* */
export const KERNEL_LINEAR = 0;
export const KERNEL_POLY = 1;
export const KERNEL_RBF = 2;
export const KERNEL_SIGMOID = 3;

/** A-SVC factory defaults (decision register) for kernel SMO path. */
export const FACTORY_KERNEL_SVC = {
  C: 1.0,
  kernel: "rbf" as const,
  gamma: "scale" as const,
  degree: 3,
  coef0: 0.0,
  shrinking: true,
  tol: 1e-3,
  maxIter: -1,
  /** Training is always OVO (libsvm); this shapes multiclass decision_function. */
  decisionFunctionShape: "ovr" as const,
  /** A-SVC-02: Platt off by factory. */
  probability: false,
} as const;

/** A-SVR factory defaults for kernel ε-SVR SMO (sklearn SVR subset). */
export const FACTORY_KERNEL_SVR = {
  C: 1.0,
  epsilon: 0.1,
  kernel: "rbf" as const,
  gamma: "scale" as const,
  degree: 3,
  coef0: 0.0,
  shrinking: true,
  tol: 1e-3,
  maxIter: -1,
} as const;

export function kernelTypeId(kernel: KernelName): number {
  if (kernel === "linear") return KERNEL_LINEAR;
  if (kernel === "poly") return KERNEL_POLY;
  if (kernel === "sigmoid") return KERNEL_SIGMOID;
  return KERNEL_RBF;
}

/** sklearn gamma='scale': 1 / (n_features * population variance of X). */
export function gammaScale(
  exports: EngineExports,
  X: number[],
  nFeatures: number,
): number {
  const m = X.length / nFeatures;
  if (!Number.isInteger(m) || m < 1) throw new Error("X shape");
  const xPtr = alloc(exports, X.length * 8);
  writeF64(exports, xPtr, X);
  const g = exports.svmGammaScale(xPtr, X.length, nFeatures);
  if (!Number.isFinite(g)) throw new Error("svmGammaScale: bad shape");
  return g;
}

export interface KernelSvcFitResult {
  /** false when the solver hit max_iter (ERR_CONVERGENCE) — sklearn ConvergenceWarning. */
  converged: boolean;
  dual: number[];
  rho: number;
  nIter: number;
  label0: number;
  label1: number;
  gamma: number;
  kernel: KernelName;
  degree: number;
  coef0: number;
  C: number;
  Xtrain: number[];
  nFeatures: number;
  nSamples: number;
  /** Platt A for this binary (or pair). Absent when probability=false. */
  probA?: number;
  /** Platt B for this binary (or pair). Absent when probability=false. */
  probB?: number;
}

export interface KernelSvcFitOptions {
  C?: number;
  kernel?: KernelName;
  gamma?: number | "scale" | "auto";
  degree?: number;
  coef0?: number;
  shrinking?: boolean;
  tol?: number;
  maxIter?: number;
  /** Multiclass decision_function layout (sklearn default ovr). Training is always OVO. */
  decisionFunctionShape?: "ovr" | "ovo";
  /** libsvm Platt 5-fold CV (sklearn probability=True). Default false. */
  probability?: boolean;
  /**
   * libsvm `random_seed` for Platt shuffle (not sklearn `random_state`).
   * Default: seed mapped from sklearn `random_state=0` (= 209652396).
   */
  randomSeed?: number;
  /**
   * Per-class multipliers on C (sklearn `class_weight` dict, or `"balanced"`).
   * Applied as weighted_C[c] = C * weight[c] for both main SMO and Platt CV.
   */
  classWeight?: Record<number, number> | "balanced";
  /** Per-sample weights (sklearn `sample_weight`); unit when omitted. */
  sampleWeights?: number[];
}

/** sklearn `compute_class_weight` for dict / balanced → parallel to sorted `classes`. */
export function computeClassWeightMultipliers(
  classes: number[],
  y: number[],
  classWeight: Record<number, number> | "balanced" | undefined,
): number[] {
  const k = classes.length;
  const out = new Array<number>(k).fill(1);
  if (classWeight == null) return out;
  if (classWeight === "balanced") {
    const counts = new Array<number>(k).fill(0);
    for (let i = 0; i < y.length; i++) {
      const yi = y[i]!;
      const ix = classes.indexOf(yi);
      if (ix < 0) throw new Error(`classWeight: unknown label ${yi}`);
      counts[ix]!++;
    }
    const n = y.length;
    for (let c = 0; c < k; c++) {
      const nC = counts[c]!;
      if (nC < 1) throw new Error("classWeight balanced: empty class");
      out[c] = n / (k * nC);
    }
    return out;
  }
  for (let c = 0; c < k; c++) {
    const lab = classes[c]!;
    if (!Object.prototype.hasOwnProperty.call(classWeight, lab)) {
      throw new Error(`classWeight missing label ${lab}`);
    }
    const w = classWeight[lab]!;
    if (!(w > 0) || !Number.isFinite(w)) {
      throw new Error(`classWeight[${lab}] must be finite > 0`);
    }
    out[c] = w;
  }
  return out;
}

/** Multiclass kernel C-SVC: one binary SMO per class pair (libsvm OVO). */
export interface KernelSvcOvoFitResult {
  classes: number[];
  /** Pair order: (0,1), (0,2), … — sklearn / libsvm */
  pairs: KernelSvcFitResult[];
  /** true only when every pairwise SMO converged. */
  converged: boolean;
  gamma: number;
  kernel: KernelName;
  degree: number;
  coef0: number;
  C: number;
  nFeatures: number;
  decisionFunctionShape: "ovr" | "ovo";
  /** True when each pair carries probA/probB. */
  probability: boolean;
}

export type KernelSvcModel = KernelSvcFitResult | KernelSvcOvoFitResult;

export function isKernelSvcOvo(fit: KernelSvcModel): fit is KernelSvcOvoFitResult {
  return Array.isArray((fit as KernelSvcOvoFitResult).pairs);
}

function resolveGamma(
  exports: EngineExports,
  X: number[],
  nFeatures: number,
  gamma: number | "scale" | "auto" | undefined,
): number {
  if (gamma === "auto") return 1.0 / nFeatures;
  if (gamma == null || gamma === "scale") return gammaScale(exports, X, nFeatures);
  return gamma;
}

function uniqueSortedY(y: number[]): number[] {
  const s = new Set(y);
  return Array.from(s).sort((a, b) => a - b);
}

/**
 * sklearn `_ovr_decision_function` for OVO → OVR scores.
 * `predictions` is 0 when the first class of the pair wins, 1 when the second wins.
 * `confidences` uses sklearn binary polarity (positive → second class of the pair).
 */
export function ovoToOvrDecision(
  predictions: number[],
  confidences: number[],
  nSamples: number,
  nClasses: number,
): number[] {
  const nPairs = (nClasses * (nClasses - 1)) / 2;
  if (
    predictions.length !== nSamples * nPairs ||
    confidences.length !== nSamples * nPairs
  ) {
    throw new Error("ovoToOvrDecision shape");
  }
  const votes = new Float64Array(nSamples * nClasses);
  const sumConf = new Float64Array(nSamples * nClasses);
  let k = 0;
  for (let i = 0; i < nClasses; i++) {
    for (let j = i + 1; j < nClasses; j++) {
      for (let s = 0; s < nSamples; s++) {
        const conf = confidences[s * nPairs + k]!;
        const pred = predictions[s * nPairs + k]!;
        sumConf[s * nClasses + i]! -= conf;
        sumConf[s * nClasses + j]! += conf;
        if (pred === 0) votes[s * nClasses + i]! += 1;
        else votes[s * nClasses + j]! += 1;
      }
      k++;
    }
  }
  const out = new Array<number>(nSamples * nClasses);
  for (let s = 0; s < nSamples; s++) {
    for (let c = 0; c < nClasses; c++) {
      const idx = s * nClasses + c;
      const sc = sumConf[idx]!;
      const transformed = sc / (3 * (Math.abs(sc) + 1));
      out[idx] = votes[idx]! + transformed;
    }
  }
  return out;
}

/**
 * Raw libsvm decision (positive → label0). Host sklearn path flips this.
 */
export function decisionKernelSvcBinaryRaw(
  ex: EngineExports,
  Xquery: number[],
  fit: KernelSvcFitResult,
): number[] {
  const nQuery = Xquery.length / fit.nFeatures;
  if (!Number.isInteger(nQuery) || nQuery < 1) throw new Error("Xquery shape");
  const qPtr = alloc(ex, Xquery.length * 8);
  writeF64(ex, qPtr, Xquery);
  const xPtr = alloc(ex, fit.Xtrain.length * 8);
  writeF64(ex, xPtr, fit.Xtrain);
  const dPtr = alloc(ex, fit.dual.length * 8);
  writeF64(ex, dPtr, fit.dual);
  const outPtr = alloc(ex, nQuery * 8);
  const rc = ex.kernelSvcDecision(
    qPtr,
    nQuery,
    xPtr,
    dPtr,
    fit.nSamples,
    fit.nFeatures,
    kernelTypeId(fit.kernel),
    fit.gamma,
    fit.degree,
    fit.coef0,
    fit.rho,
    outPtr,
  );
  if (rc !== 0) throw new KernelSvmError(rc, "kernelSvcDecision");
  return Array.from(readF64(ex, outPtr, nQuery));
}

function wasmSigmoidTrain(
  ex: EngineExports,
  decValues: number[],
  labelsPm1: number[],
): { A: number; B: number } {
  const l = decValues.length;
  if (l !== labelsPm1.length || l < 1) throw new Error("sigmoidTrain shape");
  const decPtr = alloc(ex, l * 8);
  const labPtr = alloc(ex, l * 8);
  const tPtr = alloc(ex, l * 8);
  const aPtr = alloc(ex, 8);
  const bPtr = alloc(ex, 8);
  writeF64(ex, decPtr, decValues);
  writeF64(ex, labPtr, labelsPm1);
  const rc = ex.sigmoidTrain(decPtr, labPtr, l, aPtr, bPtr, tPtr);
  if (rc !== 0) throw new KernelSvmError(rc, "sigmoidTrain");
  return { A: readF64(ex, aPtr, 1)[0]!, B: readF64(ex, bPtr, 1)[0]! };
}

function wasmMulticlassProbability(
  ex: EngineExports,
  k: number,
  pairwise: number[],
): number[] {
  if (pairwise.length !== k * k) throw new Error("pairwise shape");
  const rPtr = alloc(ex, k * k * 8);
  const pPtr = alloc(ex, k * 8);
  const qPtr = alloc(ex, k * k * 8);
  const qpPtr = alloc(ex, k * 8);
  writeF64(ex, rPtr, pairwise);
  const rc = ex.multiclassProbability(k, rPtr, pPtr, qPtr, qpPtr);
  if (rc !== 0) throw new KernelSvmError(rc, "multiclassProbability");
  return Array.from(readF64(ex, pPtr, k));
}

/**
 * libsvm `svm_binary_svc_probability` for one class pair.
 * Samples must already be grouped: all lab0 (+1) then all lab1 (−1).
 *
 * Seed: libsvm fold `train()` calls `set_seed(random_seed)` each fold, so after
 * a pair’s Platt CV the RNG is back at a fresh seed. Therefore each pair’s
 * shuffle starts from `randomSeed` (not a continued stream).
 *
 * Cp / Cn: libsvm class box constraints for +1 / −1 in yPm1 (already weighted_C).
 * Fold SMO uses C_lab0/C_lab1 after SpinoML sort (lab0=−1, lab1=+1 on ±1 data),
 * so the Wasm call passes (Cn, Cp). sampleWeightsGrouped aligns with Xgrouped.
 */
function plattBinarySvcProbability(
  ex: EngineExports,
  Xgrouped: number[],
  yPm1: number[],
  nFeatures: number,
  pairOpts: KernelSvcFitOptions,
  Cp: number,
  Cn: number,
  randomSeed: number,
  sampleWeightsGrouped?: number[],
): { A: number; B: number } {
  const l = yPm1.length;
  if (Xgrouped.length !== l * nFeatures) throw new Error("Platt X/y shape");
  if (l < 1) throw new Error("Platt empty");
  if (!(Cp > 0) || !(Cn > 0)) throw new Error("Platt Cp/Cn must be > 0");
  if (sampleWeightsGrouped != null && sampleWeightsGrouped.length !== l) {
    throw new Error("Platt sampleWeights length");
  }

  // Match libsvm: each pair’s CV shuffle begins from random_seed (fold train reseeds).
  ex.newrandSetSeed(randomSeed >>> 0);

  const perm = new Array<number>(l);
  for (let i = 0; i < l; i++) perm[i] = i;
  const permPtr = alloc(ex, l * 4);
  writeI32(ex, permPtr, perm);
  const shRc = ex.newrandShuffleI32(permPtr, l);
  if (shRc !== 0) throw new KernelSvmError(shRc, "newrandShuffleI32");
  const shuffled = Array.from(readI32(ex, permPtr, l));

  const decValues = new Array<number>(l).fill(0);
  const nrFold = 5;
  // libsvm: subparam.C=1 with weight[+1]=Cp, weight[−1]=Cn.
  // SpinoML SMO Cp/Cn args are C for dual +1/−1 after lab0→+1 (sorted lab0 < lab1).
  // On ±1 folds lab0=−1, lab1=+1 → pass (Cn, Cp).
  const foldOpts: KernelSvcFitOptions = {
    ...pairOpts,
    C: 1,
    probability: false,
  };

  for (let fold = 0; fold < nrFold; fold++) {
    const begin = Math.floor((fold * l) / nrFold);
    const end = Math.floor(((fold + 1) * l) / nrFold);
    const Xtr: number[] = [];
    const ytr: number[] = [];
    const wtr: number[] = [];
    for (let j = 0; j < begin; j++) {
      const idx = shuffled[j]!;
      const base = idx * nFeatures;
      for (let t = 0; t < nFeatures; t++) Xtr.push(Xgrouped[base + t]!);
      ytr.push(yPm1[idx]!);
      wtr.push(sampleWeightsGrouped?.[idx] ?? 1);
    }
    for (let j = end; j < l; j++) {
      const idx = shuffled[j]!;
      const base = idx * nFeatures;
      for (let t = 0; t < nFeatures; t++) Xtr.push(Xgrouped[base + t]!);
      ytr.push(yPm1[idx]!);
      wtr.push(sampleWeightsGrouped?.[idx] ?? 1);
    }

    let pCount = 0;
    let nCount = 0;
    for (let j = 0; j < ytr.length; j++) {
      if (ytr[j]! > 0) pCount++;
      else nCount++;
    }

    if (pCount === 0 && nCount === 0) {
      for (let j = begin; j < end; j++) decValues[shuffled[j]!] = 0;
    } else if (pCount > 0 && nCount === 0) {
      for (let j = begin; j < end; j++) decValues[shuffled[j]!] = 1;
    } else if (pCount === 0 && nCount > 0) {
      for (let j = begin; j < end; j++) decValues[shuffled[j]!] = -1;
    } else {
      const foldFit = fitKernelSvcBinary(ex, Xtr, ytr, nFeatures, {
        ...foldOpts,
        // C for lab0=−1, lab1=+1 (sorted ±1)
        Cp: Cn,
        Cn: Cp,
        sampleWeights: wtr,
      });
      // ±1 labels: label0=-1, label1=+1. sklearn decision = raw*(-1) = Platt corrected.
      const Xte: number[] = [];
      const teIdx: number[] = [];
      for (let j = begin; j < end; j++) {
        const idx = shuffled[j]!;
        teIdx.push(idx);
        const base = idx * nFeatures;
        for (let t = 0; t < nFeatures; t++) Xte.push(Xgrouped[base + t]!);
      }
      const scores = decisionKernelSvcBinary(ex, Xte, foldFit);
      for (let a = 0; a < teIdx.length; a++) {
        decValues[teIdx[a]!] = scores[a]!;
      }
    }
  }

  return wasmSigmoidTrain(ex, decValues, yPm1);
}

/** Build libsvm pair sub-problem: lab0 rows as +1, then lab1 rows as −1. */
function buildGroupedPair(
  X: number[],
  y: number[],
  nFeatures: number,
  lab0: number,
  lab1: number,
  sampleWeights?: number[],
): { Xg: number[]; yPm1: number[]; Wg: number[] } {
  const X0: number[] = [];
  const X1: number[] = [];
  const W0: number[] = [];
  const W1: number[] = [];
  for (let r = 0; r < y.length; r++) {
    const yi = y[r]!;
    if (yi !== lab0 && yi !== lab1) continue;
    const base = r * nFeatures;
    const row: number[] = [];
    for (let t = 0; t < nFeatures; t++) row.push(X[base + t]!);
    const w = sampleWeights?.[r] ?? 1;
    if (yi === lab0) {
      X0.push(...row);
      W0.push(w);
    } else {
      X1.push(...row);
      W1.push(w);
    }
  }
  const n0 = X0.length / nFeatures;
  const n1 = X1.length / nFeatures;
  const yPm1 = new Array<number>(n0 + n1);
  for (let i = 0; i < n0; i++) yPm1[i] = 1;
  for (let i = 0; i < n1; i++) yPm1[n0 + i] = -1;
  return { Xg: X0.concat(X1), yPm1, Wg: W0.concat(W1) };
}

export function fitKernelSvcBinary(
  ex: EngineExports,
  X: number[],
  y: number[],
  nFeatures: number,
  options: KernelSvcFitOptions & { Cp?: number; Cn?: number } = {},
): KernelSvcFitResult {
  const m = y.length;
  if (X.length !== m * nFeatures) throw new Error("X/y shape");
  if (m < 2) throw new Error("need ≥2 samples");

  const kernel = options.kernel ?? FACTORY_KERNEL_SVC.kernel;
  const C = options.C ?? FACTORY_KERNEL_SVC.C;
  const degree = options.degree ?? FACTORY_KERNEL_SVC.degree;
  const coef0 = options.coef0 ?? FACTORY_KERNEL_SVC.coef0;
  const shrinking = options.shrinking ?? FACTORY_KERNEL_SVC.shrinking;
  const tol = options.tol ?? FACTORY_KERNEL_SVC.tol;
  const maxIter = options.maxIter ?? FACTORY_KERNEL_SVC.maxIter;
  const gamma = resolveGamma(ex, X, nFeatures, options.gamma);

  // Explicit Cp/Cn (Platt folds) win; else classWeight on the two labels in y.
  let Cp = options.Cp;
  let Cn = options.Cn;
  if (Cp == null || Cn == null) {
    const labs = uniqueSortedY(y);
    if (labs.length !== 2) throw new Error("binary fit needs exactly 2 classes");
    const mult = computeClassWeightMultipliers(labs, y, options.classWeight);
    Cp = Cp ?? C * mult[0]!;
    Cn = Cn ?? C * mult[1]!;
  }
  if (options.sampleWeights != null && options.sampleWeights.length !== m) {
    throw new Error("sampleWeights length must match y");
  }

  const xPtr = alloc(ex, X.length * 8);
  const yPtr = alloc(ex, y.length * 8);
  writeF64(ex, xPtr, X);
  writeF64(ex, yPtr, y);
  let wPtr = 0;
  if (options.sampleWeights) {
    wPtr = alloc(ex, m * 8);
    writeF64(ex, wPtr, options.sampleWeights);
  }
  const dualPtr = alloc(ex, m * 8);
  const rhoPtr = alloc(ex, 8);
  const nIterPtr = alloc(ex, 8);
  const lab0Ptr = alloc(ex, 8);
  const lab1Ptr = alloc(ex, 8);
  const scratchBytes = ex.kernelSvcScratchBytes(m, nFeatures);
  const scratch = alloc(ex, scratchBytes);

  const rc = ex.kernelSvcFitBinary(
    xPtr,
    yPtr,
    m,
    nFeatures,
    kernelTypeId(kernel),
    gamma,
    degree,
    coef0,
    Cp,
    Cn,
    wPtr,
    tol,
    shrinking ? 1 : 0,
    maxIter,
    dualPtr,
    rhoPtr,
    nIterPtr,
    lab0Ptr,
    lab1Ptr,
    scratch,
  );
  if (rc !== 0 && rc !== -5) throw new KernelSvmError(rc, "kernelSvcFitBinary");

  return {
    converged: rc === 0,
    dual: Array.from(readF64(ex, dualPtr, m)),
    rho: readF64(ex, rhoPtr, 1)[0]!,
    nIter: readF64(ex, nIterPtr, 1)[0]!,
    label0: readF64(ex, lab0Ptr, 1)[0]!,
    label1: readF64(ex, lab1Ptr, 1)[0]!,
    gamma,
    kernel,
    degree,
    coef0,
    C,
    Xtrain: X.slice(),
    nFeatures,
    nSamples: m,
  };
}

/**
 * Kernel C-SVC fit: binary SMO, or libsvm one-vs-one for ≥3 classes.
 * Gamma ('scale'/'auto') is resolved once on the full training matrix (sklearn).
 * When `probability=true`, fits Platt A/B via libsvm 5-fold CV (Wasm-only).
 */
export function fitKernelSvc(
  ex: EngineExports,
  X: number[],
  y: number[],
  nFeatures: number,
  options: KernelSvcFitOptions = {},
): KernelSvcModel {
  const m = y.length;
  if (X.length !== m * nFeatures) throw new Error("X/y shape");
  if (m < 2) throw new Error("need ≥2 samples");

  const classes = uniqueSortedY(y);
  if (classes.length < 2) throw new Error("need ≥2 classes");

  const kernel = options.kernel ?? FACTORY_KERNEL_SVC.kernel;
  const C = options.C ?? FACTORY_KERNEL_SVC.C;
  const degree = options.degree ?? FACTORY_KERNEL_SVC.degree;
  const coef0 = options.coef0 ?? FACTORY_KERNEL_SVC.coef0;
  const shrinking = options.shrinking ?? FACTORY_KERNEL_SVC.shrinking;
  const tol = options.tol ?? FACTORY_KERNEL_SVC.tol;
  const maxIter = options.maxIter ?? FACTORY_KERNEL_SVC.maxIter;
  const decisionFunctionShape =
    options.decisionFunctionShape ?? FACTORY_KERNEL_SVC.decisionFunctionShape;
  const probability =
    options.probability ?? FACTORY_KERNEL_SVC.probability;
  const randomSeed =
    options.randomSeed ?? SKLEARN_LIBSVM_SEED_RANDOM_STATE_0;
  const gamma = resolveGamma(ex, X, nFeatures, options.gamma);
  const sampleWeights = options.sampleWeights;
  if (sampleWeights != null && sampleWeights.length !== m) {
    throw new Error("sampleWeights length must match y");
  }
  const classMult = computeClassWeightMultipliers(
    classes,
    y,
    options.classWeight,
  );
  const weightedC = classMult.map((w) => C * w);

  const pairOpts: KernelSvcFitOptions = {
    kernel,
    C,
    gamma,
    degree,
    coef0,
    shrinking,
    tol,
    maxIter,
  };

  if (classes.length === 2) {
    const lab0 = classes[0]!;
    const lab1 = classes[1]!;
    const Cp = weightedC[0]!;
    const Cn = weightedC[1]!;
    let probAB: { A: number; B: number } | undefined;
    if (probability) {
      const { Xg, yPm1, Wg } = buildGroupedPair(
        X,
        y,
        nFeatures,
        lab0,
        lab1,
        sampleWeights,
      );
      // Grouped: lab0→+1, lab1→−1 → libsvm Cp/Cn = weighted_C for those classes.
      probAB = plattBinarySvcProbability(
        ex,
        Xg,
        yPm1,
        nFeatures,
        pairOpts,
        Cp,
        Cn,
        randomSeed,
        Wg,
      );
    }
    const fit = fitKernelSvcBinary(ex, X, y, nFeatures, {
      ...pairOpts,
      Cp,
      Cn,
      ...(sampleWeights ? { sampleWeights } : {}),
    });
    if (probAB) {
      fit.probA = probAB.A;
      fit.probB = probAB.B;
    }
    return fit;
  }

  const pairs: KernelSvcFitResult[] = [];
  for (let i = 0; i < classes.length; i++) {
    for (let j = i + 1; j < classes.length; j++) {
      const ci = classes[i]!;
      const cj = classes[j]!;
      const Xsub: number[] = [];
      const ysub: number[] = [];
      const wsub: number[] = [];
      for (let r = 0; r < m; r++) {
        const yi = y[r]!;
        if (yi !== ci && yi !== cj) continue;
        const base = r * nFeatures;
        for (let t = 0; t < nFeatures; t++) Xsub.push(X[base + t]!);
        ysub.push(yi);
        wsub.push(sampleWeights?.[r] ?? 1);
      }
      if (ysub.length < 2) {
        throw new Error(`OVO pair (${ci},${cj}) has fewer than 2 samples`);
      }

      const Cp = weightedC[i]!;
      const Cn = weightedC[j]!;
      let probAB: { A: number; B: number } | undefined;
      if (probability) {
        const { Xg, yPm1, Wg } = buildGroupedPair(
          Xsub,
          ysub,
          nFeatures,
          ci,
          cj,
          wsub,
        );
        probAB = plattBinarySvcProbability(
          ex,
          Xg,
          yPm1,
          nFeatures,
          pairOpts,
          Cp,
          Cn,
          randomSeed,
          Wg,
        );
      }

      const fit = fitKernelSvcBinary(ex, Xsub, ysub, nFeatures, {
        ...pairOpts,
        Cp,
        Cn,
        sampleWeights: wsub,
      });
      if (fit.label0 !== ci || fit.label1 !== cj) {
        throw new Error(
          `OVO pair label order mismatch: expected (${ci},${cj}) got (${fit.label0},${fit.label1})`,
        );
      }
      if (probAB) {
        fit.probA = probAB.A;
        fit.probB = probAB.B;
      }
      pairs.push(fit);
    }
  }

  return {
    classes,
    pairs,
    converged: pairs.every((p) => p.converged),
    gamma,
    kernel,
    degree,
    coef0,
    C,
    nFeatures,
    decisionFunctionShape,
    probability,
  };
}

/**
 * sklearn-compatible decision_function for binary SVC:
 * positive → label1 (second sorted label).
 */
export function decisionKernelSvcBinary(
  ex: EngineExports,
  Xquery: number[],
  fit: KernelSvcFitResult,
): number[] {
  // Flip to sklearn decision_function sign (label1 positive)
  return decisionKernelSvcBinaryRaw(ex, Xquery, fit).map((s) => -s);
}

/** @deprecated use decisionKernelSvcBinary or decisionKernelSvc */
export function decisionKernelSvc(
  ex: EngineExports,
  Xquery: number[],
  fit: KernelSvcFitResult,
): number[] {
  return decisionKernelSvcBinary(ex, Xquery, fit);
}

/**
 * Pairwise OVO decisions in sklearn binary polarity (positive → higher class).
 * Length nQuery * nPairs, pair order (0,1), (0,2), …
 */
export function decisionKernelSvcOvo(
  ex: EngineExports,
  Xquery: number[],
  fit: KernelSvcOvoFitResult,
): number[] {
  const nQuery = Xquery.length / fit.nFeatures;
  if (!Number.isInteger(nQuery) || nQuery < 1) throw new Error("Xquery shape");
  const nPairs = fit.pairs.length;
  const out = new Array<number>(nQuery * nPairs);
  for (let p = 0; p < nPairs; p++) {
    const dec = decisionKernelSvcBinary(ex, Xquery, fit.pairs[p]!);
    for (let s = 0; s < nQuery; s++) {
      out[s * nPairs + p] = dec[s]!;
    }
  }
  return out;
}

/**
 * Multiclass / binary decision_function matching sklearn SVC defaults
 * (`decision_function_shape='ovr'` → n_classes columns; `'ovo'` → n_pairs).
 */
export function decisionKernelSvcModel(
  ex: EngineExports,
  Xquery: number[],
  fit: KernelSvcModel,
): number[] {
  if (!isKernelSvcOvo(fit)) {
    return decisionKernelSvcBinary(ex, Xquery, fit);
  }
  const nQuery = Xquery.length / fit.nFeatures;
  if (!Number.isInteger(nQuery) || nQuery < 1) throw new Error("Xquery shape");
  const ovo = decisionKernelSvcOvo(ex, Xquery, fit);
  // scikit-learn's decision_function_shape='ovo' gives libsvm's pairwise values: positive → the FIRST class
  // of the pair (i < j); internally (voting, the ovr transform) positive means the second.
  if (fit.decisionFunctionShape === "ovo") return ovo.map((v) => -v);
  const nClasses = fit.classes.length;
  const nPairs = fit.pairs.length;
  const predictions = new Array<number>(nQuery * nPairs);
  for (let i = 0; i < ovo.length; i++) {
    predictions[i] = ovo[i]! > 0 ? 1 : 0;
  }
  return ovoToOvrDecision(predictions, ovo, nQuery, nClasses);
}

export function predictKernelSvc(
  ex: EngineExports,
  Xquery: number[],
  fit: KernelSvcModel,
): number[] {
  if (!isKernelSvcOvo(fit)) {
    const scores = decisionKernelSvcBinary(ex, Xquery, fit);
    return scores.map((s) => (s >= 0 ? fit.label1 : fit.label0));
  }
  const nQuery = Xquery.length / fit.nFeatures;
  if (!Number.isInteger(nQuery) || nQuery < 1) throw new Error("Xquery shape");
  const nClasses = fit.classes.length;
  const ovo = decisionKernelSvcOvo(ex, Xquery, fit);
  const nPairs = fit.pairs.length;
  const votes = new Float64Array(nQuery * nClasses);
  let p = 0;
  for (let i = 0; i < nClasses; i++) {
    for (let j = i + 1; j < nClasses; j++) {
      for (let s = 0; s < nQuery; s++) {
        const d = ovo[s * nPairs + p]!;
        if (d > 0) votes[s * nClasses + j]! += 1;
        else votes[s * nClasses + i]! += 1;
      }
      p++;
    }
  }
  const out = new Array<number>(nQuery);
  for (let s = 0; s < nQuery; s++) {
    let best = 0;
    let bestV = votes[s * nClasses]!;
    for (let c = 1; c < nClasses; c++) {
      const v = votes[s * nClasses + c]!;
      if (v > bestV) {
        bestV = v;
        best = c;
      }
    }
    out[s] = fit.classes[best]!;
  }
  return out;
}

function clipPlattProb(p: number): number {
  if (p < PLATT_MIN_PROB) return PLATT_MIN_PROB;
  if (p > 1 - PLATT_MIN_PROB) return 1 - PLATT_MIN_PROB;
  return p;
}

/**
 * libsvm / sklearn `predict_proba` for kernel C-SVC with Platt fitted.
 * Uses raw libsvm decision polarity (positive → label0 / pair class i).
 */
export function predictProbaKernelSvc(
  ex: EngineExports,
  Xquery: number[],
  fit: KernelSvcModel,
): { proba: number[]; labels: number[] } {
  if (!isKernelSvcOvo(fit)) {
    if (fit.probA == null || fit.probB == null) {
      throw new Error("predict_proba requires probability=True at fit");
    }
    const raw = decisionKernelSvcBinaryRaw(ex, Xquery, fit);
    const proba: number[] = [];
    for (let s = 0; s < raw.length; s++) {
      const p0 = clipPlattProb(ex.sigmoidPredict(raw[s]!, fit.probA, fit.probB));
      // binary multiclass_probability(k=2) → [p0, 1-p0] after Wu (exact for k=2 path)
      const pairwise = [0, p0, 1 - p0, 0];
      const p = wasmMulticlassProbability(ex, 2, pairwise);
      proba.push(p[0]!, p[1]!);
    }
    return { proba, labels: [fit.label0, fit.label1] };
  }

  if (!fit.probability || fit.pairs.some((p) => p.probA == null || p.probB == null)) {
    throw new Error("predict_proba requires probability=True at fit");
  }

  const nQuery = Xquery.length / fit.nFeatures;
  if (!Number.isInteger(nQuery) || nQuery < 1) throw new Error("Xquery shape");
  const nClasses = fit.classes.length;
  const nPairs = fit.pairs.length;
  const proba = new Array<number>(nQuery * nClasses);

  for (let s = 0; s < nQuery; s++) {
    const row = Xquery.slice(s * fit.nFeatures, (s + 1) * fit.nFeatures);
    const pairwise = new Array<number>(nClasses * nClasses).fill(0);
    let k = 0;
    for (let i = 0; i < nClasses; i++) {
      for (let j = i + 1; j < nClasses; j++) {
        const pair = fit.pairs[k]!;
        const raw = decisionKernelSvcBinaryRaw(ex, row, pair)[0]!;
        const pij = clipPlattProb(
          ex.sigmoidPredict(raw, pair.probA!, pair.probB!),
        );
        pairwise[i * nClasses + j] = pij;
        pairwise[j * nClasses + i] = 1 - pij;
        k++;
      }
    }
    void nPairs;
    const p = wasmMulticlassProbability(ex, nClasses, pairwise);
    for (let c = 0; c < nClasses; c++) {
      proba[s * nClasses + c] = p[c]!;
    }
  }

  return { proba, labels: fit.classes.slice() };
}

export interface KernelSvrFitResult {
  /** false when the solver hit max_iter (ERR_CONVERGENCE) — sklearn ConvergenceWarning. */
  converged: boolean;
  dual: number[];
  rho: number;
  nIter: number;
  gamma: number;
  kernel: KernelName;
  degree: number;
  coef0: number;
  C: number;
  epsilon: number;
  Xtrain: number[];
  nFeatures: number;
  nSamples: number;
}

export interface KernelSvrFitOptions {
  C?: number;
  epsilon?: number;
  kernel?: KernelName;
  gamma?: number | "scale" | "auto";
  degree?: number;
  coef0?: number;
  shrinking?: boolean;
  tol?: number;
  maxIter?: number;
}

export function fitKernelSvr(
  ex: EngineExports,
  X: number[],
  y: number[],
  nFeatures: number,
  options: KernelSvrFitOptions = {},
): KernelSvrFitResult {
  const m = y.length;
  if (X.length !== m * nFeatures) throw new Error("X/y shape");
  if (m < 1) throw new Error("need ≥1 samples");

  const kernel = options.kernel ?? FACTORY_KERNEL_SVR.kernel;
  const C = options.C ?? FACTORY_KERNEL_SVR.C;
  const epsilon = options.epsilon ?? FACTORY_KERNEL_SVR.epsilon;
  const degree = options.degree ?? FACTORY_KERNEL_SVR.degree;
  const coef0 = options.coef0 ?? FACTORY_KERNEL_SVR.coef0;
  const shrinking = options.shrinking ?? FACTORY_KERNEL_SVR.shrinking;
  const tol = options.tol ?? FACTORY_KERNEL_SVR.tol;
  const maxIter = options.maxIter ?? FACTORY_KERNEL_SVR.maxIter;

  let gamma: number;
  if (options.gamma === "auto") {
    gamma = 1.0 / nFeatures;
  } else if (options.gamma == null || options.gamma === "scale") {
    gamma = gammaScale(ex, X, nFeatures);
  } else {
    gamma = options.gamma;
  }

  const xPtr = alloc(ex, X.length * 8);
  const yPtr = alloc(ex, y.length * 8);
  writeF64(ex, xPtr, X);
  writeF64(ex, yPtr, y);
  const dualPtr = alloc(ex, m * 8);
  const rhoPtr = alloc(ex, 8);
  const nIterPtr = alloc(ex, 8);
  const scratchBytes = ex.kernelSvrScratchBytes(m, nFeatures);
  const scratch = alloc(ex, scratchBytes);

  const rc = ex.kernelSvrFit(
    xPtr,
    yPtr,
    m,
    nFeatures,
    kernelTypeId(kernel),
    gamma,
    degree,
    coef0,
    C,
    epsilon,
    tol,
    shrinking ? 1 : 0,
    maxIter,
    dualPtr,
    rhoPtr,
    nIterPtr,
    scratch,
  );
  if (rc !== 0 && rc !== -5) throw new KernelSvmError(rc, "kernelSvrFit");

  return {
    converged: rc === 0,
    dual: Array.from(readF64(ex, dualPtr, m)),
    rho: readF64(ex, rhoPtr, 1)[0]!,
    nIter: readF64(ex, nIterPtr, 1)[0]!,
    gamma,
    kernel,
    degree,
    coef0,
    C,
    epsilon,
    Xtrain: X.slice(),
    nFeatures,
    nSamples: m,
  };
}

/** sklearn SVR.predict / decision_function (identical for regression). */
export function predictKernelSvr(
  ex: EngineExports,
  Xquery: number[],
  fit: KernelSvrFitResult,
): number[] {
  const nQuery = Xquery.length / fit.nFeatures;
  if (!Number.isInteger(nQuery) || nQuery < 1) throw new Error("Xquery shape");
  const qPtr = alloc(ex, Xquery.length * 8);
  writeF64(ex, qPtr, Xquery);
  const xPtr = alloc(ex, fit.Xtrain.length * 8);
  writeF64(ex, xPtr, fit.Xtrain);
  const dPtr = alloc(ex, fit.dual.length * 8);
  writeF64(ex, dPtr, fit.dual);
  const outPtr = alloc(ex, nQuery * 8);
  const rc = ex.kernelSvrPredict(
    qPtr,
    nQuery,
    xPtr,
    dPtr,
    fit.nSamples,
    fit.nFeatures,
    kernelTypeId(fit.kernel),
    fit.gamma,
    fit.degree,
    fit.coef0,
    fit.rho,
    outPtr,
  );
  if (rc !== 0) throw new KernelSvmError(rc, "kernelSvrPredict");
  return Array.from(readF64(ex, outPtr, nQuery));
}
