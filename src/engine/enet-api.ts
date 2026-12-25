/**
 * Host wrappers for Wasm Lasso / Elastic Net CD (A-LA / A-EN).
 * selection=cyclic|random; positive forces non-negative coefs.
 * No JS numerical fallback.
 */

import type { EngineExports } from "./types";
import { alloc, readF64, writeF64 } from "./memory";
import { neumaierSum, seedPrng, selectStream } from "./api";
import { centerXy, enetAlphaMax, interceptFromMeans, logGrid } from "./linear-inference-api";
import { mse } from "./metrics-api";

export class EnetError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(`Wasm ElasticNet/Lasso ${label} failed with code ${code}`);
    this.name = "EnetError";
  }
}

export type EnetSelection = "cyclic" | "random";

export const FACTORY_LASSO = {
  alpha: 1.0,
  fitIntercept: true,
  tol: 1e-4,
  maxIter: 1000,
  selection: "cyclic" as EnetSelection,
  positive: false,
  seed: 0n,
} as const;

export const FACTORY_ELASTIC_NET = {
  alpha: 1.0,
  l1Ratio: 0.5,
  fitIntercept: true,
  tol: 1e-4,
  maxIter: 1000,
  selection: "cyclic" as EnetSelection,
  positive: false,
  seed: 0n,
} as const;

export interface EnetFitResult {
  /** false when the solver hit max_iter (ERR_CONVERGENCE) — sklearn ConvergenceWarning. */
  converged: boolean;
  coef: number[];
  intercept: number;
  dualGap: number;
  nIter: number;
  nFeatures: number;
  alpha: number;
  l1Ratio: number;
  selection: EnetSelection;
  positive: boolean;
}

export function fitElasticNet(
  exports: EngineExports,
  X: number[],
  y: number[],
  nFeatures: number,
  options: {
    alpha?: number;
    l1Ratio?: number;
    fitIntercept?: boolean;
    tol?: number;
    maxIter?: number;
    selection?: EnetSelection;
    positive?: boolean;
    seed?: bigint;
    /** Warm start (coefficient path): starting coefficients. */
    initialCoef?: number[];
  } = {},
): EnetFitResult {
  const m = X.length / nFeatures;
  if (!Number.isInteger(m) || m !== y.length) throw new Error("X/y shape");
  const alpha = options.alpha ?? FACTORY_ELASTIC_NET.alpha;
  const l1Ratio = options.l1Ratio ?? FACTORY_ELASTIC_NET.l1Ratio;
  const fitIntercept = options.fitIntercept ?? FACTORY_ELASTIC_NET.fitIntercept;
  const tol = options.tol ?? FACTORY_ELASTIC_NET.tol;
  const maxIter = options.maxIter ?? FACTORY_ELASTIC_NET.maxIter;
  const selection = options.selection ?? FACTORY_ELASTIC_NET.selection;
  const positive = options.positive ?? FACTORY_ELASTIC_NET.positive;
  const seed = options.seed ?? FACTORY_ELASTIC_NET.seed;

  if (selection !== "cyclic" && selection !== "random") {
    throw new Error("selection must be cyclic or random");
  }

  let Xwork = X;
  let ywork = y;
  let xMean: number[] = new Array(nFeatures).fill(0);
  let yMean = 0;
  if (fitIntercept) {
    const c = centerXy(exports, X, y, m, nFeatures);
    Xwork = c.Xc;
    ywork = c.yc;
    xMean = c.xMean;
    yMean = c.yMean;
  }

  if (selection === "random") {
    seedPrng(exports, seed);
    selectStream(exports, "model");
  }

  const xPtr = alloc(exports, Xwork.length * 8);
  const yPtr = alloc(exports, ywork.length * 8);
  writeF64(exports, xPtr, Xwork);
  writeF64(exports, yPtr, ywork);
  const coef = alloc(exports, nFeatures * 8);
  writeF64(exports, coef, options.initialCoef && options.initialCoef.length === nFeatures ? options.initialCoef : new Array<number>(nFeatures).fill(0));
  const residual = alloc(exports, m * 8);
  const normCols = alloc(exports, nFeatures * 8);
  const xtA = alloc(exports, nFeatures * 8);
  const outGap = alloc(exports, 8);
  const outNIter = alloc(exports, 8);
  const outTol = alloc(exports, 8);

  const rc = exports.enetFitCd(
    xPtr,
    yPtr,
    m,
    nFeatures,
    alpha,
    l1Ratio,
    tol,
    maxIter,
    selection === "random" ? 1 : 0,
    positive ? 1 : 0,
    coef,
    residual,
    normCols,
    xtA,
    outGap,
    outNIter,
    outTol,
  );
  // ERR_CONVERGENCE (-5) still returns coefficients; treat as soft warning via gap
  if (rc !== 0 && rc !== -5) throw new EnetError(rc, "enetFitCd");

  const coefArr = Array.from(readF64(exports, coef, nFeatures));
  if (positive) {
    for (let j = 0; j < coefArr.length; j++) {
      if (coefArr[j]! < 0) coefArr[j] = 0;
    }
  }
  const intercept = fitIntercept ? interceptFromMeans(exports, xMean, coefArr, yMean) : 0;
  return {
    converged: rc === 0,
    coef: coefArr,
    intercept,
    dualGap: readF64(exports, outGap, 1)[0]!,
    nIter: readF64(exports, outNIter, 1)[0]!,
    nFeatures,
    alpha,
    l1Ratio,
    selection,
    positive,
  };
}

export function fitLasso(
  exports: EngineExports,
  X: number[],
  y: number[],
  nFeatures: number,
  options: {
    alpha?: number;
    fitIntercept?: boolean;
    tol?: number;
    maxIter?: number;
    selection?: EnetSelection;
    positive?: boolean;
    seed?: bigint;
  } = {},
): EnetFitResult {
  return fitElasticNet(exports, X, y, nFeatures, {
    ...options,
    l1Ratio: 1.0,
    alpha: options.alpha ?? FACTORY_LASSO.alpha,
    fitIntercept: options.fitIntercept ?? FACTORY_LASSO.fitIntercept,
    tol: options.tol ?? FACTORY_LASSO.tol,
    maxIter: options.maxIter ?? FACTORY_LASSO.maxIter,
    selection: options.selection ?? FACTORY_LASSO.selection,
    positive: options.positive ?? FACTORY_LASSO.positive,
    seed: options.seed ?? FACTORY_LASSO.seed,
  });
}

export function predictEnet(
  exports: EngineExports,
  X: number[],
  fit: EnetFitResult,
): number[] {
  const m = X.length / fit.nFeatures;
  if (!Number.isInteger(m)) throw new Error("X shape");
  const xPtr = alloc(exports, Math.max(X.length, 1) * 8);
  if (X.length) writeF64(exports, xPtr, X);
  const cPtr = alloc(exports, fit.coef.length * 8);
  writeF64(exports, cPtr, fit.coef);
  const out = alloc(exports, Math.max(m, 1) * 8);
  const rc = exports.linearPredict(
    xPtr,
    cPtr,
    fit.intercept,
    m,
    fit.nFeatures,
    out,
  );
  if (rc !== 0) throw new EnetError(rc, "linearPredict");
  return Array.from(readF64(exports, out, m));
}

export interface EnetPathOptions {
  l1Ratio?: number;
  /** Explicit grid (descending); otherwise nAlphas log-spaced values from α_max down to eps·α_max. */
  alphas?: number[];
  nAlphas?: number;
  eps?: number;
  fitIntercept?: boolean;
  tol?: number;
  maxIter?: number;
  selection?: EnetSelection;
  positive?: boolean;
  seed?: bigint;
}

/** Grid of sklearn _alpha_grid: α_max = max|Xcᵀyc| / (n·l1_ratio), log-spaced down to eps·α_max. */
export function enetAlphaGrid(exports: EngineExports, X: number[], y: number[], nFeatures: number, o: EnetPathOptions = {}): number[] {
  const m = y.length;
  const l1 = o.l1Ratio ?? 1;
  if (!(l1 > 0)) throw new Error("An automatic alpha grid needs l1Ratio > 0: give explicit alphas.");
  const c = (o.fitIntercept ?? true) ? centerXy(exports, X, y, m, nFeatures) : { Xc: X, yc: y };
  const amax = enetAlphaMax(exports, c.Xc, c.yc, m, nFeatures, l1);
  if (!(amax > 0)) return [1e-10];
  return logGrid(exports, amax, amax * (o.eps ?? 1e-3), o.nAlphas ?? 100);
}

/** Coefficient path with warm starts (sklearn enet_path / lasso_path). */
export function enetPath(exports: EngineExports, X: number[], y: number[], nFeatures: number, o: EnetPathOptions = {}): { alphas: number[]; fits: EnetFitResult[] } {
  const alphas = o.alphas ?? enetAlphaGrid(exports, X, y, nFeatures, o);
  const fits: EnetFitResult[] = [];
  let prev: number[] | undefined;
  for (const alpha of alphas) {
    const f = fitElasticNet(exports, X, y, nFeatures, {
      alpha,
      l1Ratio: o.l1Ratio ?? 1,
      fitIntercept: o.fitIntercept ?? true,
      tol: o.tol ?? FACTORY_ELASTIC_NET.tol,
      maxIter: o.maxIter ?? FACTORY_ELASTIC_NET.maxIter,
      selection: o.selection ?? "cyclic",
      positive: o.positive ?? false,
      seed: o.seed ?? 0n,
      ...(prev ? { initialCoef: prev } : {}),
    });
    fits.push(f);
    prev = f.coef;
  }
  return { alphas, fits };
}

/**
 * sklearn LassoCV / ElasticNetCV (cv = unshuffled K-fold): the grid comes from
 * all rows, each fold fits the path on its training part and scores MSE on
 * the rest; the alpha with the lowest mean MSE is refitted on all rows.
 */
export function enetCv(
  exports: EngineExports,
  X: number[],
  y: number[],
  nFeatures: number,
  o: EnetPathOptions & { folds?: number } = {},
): { alpha: number; alphas: number[]; mseMean: number[]; msePerFold: number[][]; fit: EnetFitResult } {
  const m = y.length;
  const k = o.folds ?? 5;
  if (k < 2 || k > m) throw new Error(`Cross-validation needs 2 ≤ folds ≤ rows (${m}).`);
  const alphas = o.alphas ?? enetAlphaGrid(exports, X, y, nFeatures, o);
  const msePerFold: number[][] = [];
  let start = 0;
  for (let f = 0; f < k; f++) {
    const size = Math.floor(m / k) + (f < m % k ? 1 : 0);
    const test = Array.from({ length: size }, (_, i) => start + i);
    start += size;
    const inTest = new Set(test);
    const train = Array.from({ length: m }, (_, i) => i).filter((i) => !inTest.has(i));
    const pick = (rows: number[]) => rows.flatMap((i) => X.slice(i * nFeatures, (i + 1) * nFeatures));
    const path = enetPath(exports, pick(train), train.map((i) => y[i]!), nFeatures, { ...o, alphas });
    const Xt = pick(test);
    const yt = test.map((i) => y[i]!);
    msePerFold.push(path.fits.map((fit) => mse(exports, yt, predictEnet(exports, Xt, fit)).value));
  }
  const mseMean = alphas.map((_, a) => neumaierSum(exports, msePerFold.map((r) => r[a]!)) / k);
  let best = 0;
  for (let a = 1; a < alphas.length; a++) if (mseMean[a]! < mseMean[best]!) best = a;
  const fit = fitElasticNet(exports, X, y, nFeatures, {
    alpha: alphas[best]!,
    l1Ratio: o.l1Ratio ?? 1,
    fitIntercept: o.fitIntercept ?? true,
    tol: o.tol ?? FACTORY_ELASTIC_NET.tol,
    maxIter: o.maxIter ?? FACTORY_ELASTIC_NET.maxIter,
    selection: o.selection ?? "cyclic",
    positive: o.positive ?? false,
    seed: o.seed ?? 0n,
  });
  return { alpha: alphas[best]!, alphas, mseMean, msePerFold, fit };
}
