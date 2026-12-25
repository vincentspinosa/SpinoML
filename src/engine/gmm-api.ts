/**
 * Host wrappers for Wasm Gaussian Mixture (A-GM). No JS numerical fallback.
 */

import type { EngineExports } from "./types";
import { scratchBytes as kmeansScratchBytes } from "./kmeans-api";
import { alloc, readF64, readI32, writeF64 } from "./memory";
import { seedPrng, selectStream } from "./api";

export class GmmError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(`Wasm GMM ${label} failed with code ${code}`);
    this.name = "GmmError";
  }
}

export const FACTORY_GMM = {
  nComponents: 1,
  covarianceType: "full" as "full" | "tied" | "diag" | "spherical",
  tol: 1e-3,
  regCovar: 1e-6,
  maxIter: 100,
  nInit: 1,
  initParams: "kmeans" as "kmeans" | "random",
  seed: 0n,
} as const;

export interface GmmFitResult {
  weights: number[];
  means: number[];
  covariances: number[];
  responsibilities: number[];
  nComponents: number;
  nFeatures: number;
  covarianceType: "full" | "tied" | "diag" | "spherical";
  lowerBound: number;
  nIter: number;
  converged: boolean;
}

function covTypeId(t: "full" | "tied" | "diag" | "spherical"): number {
  if (t === "tied") return 1;
  if (t === "diag") return 2;
  if (t === "spherical") return 3;
  return 0;
}

function covSize(
  t: "full" | "tied" | "diag" | "spherical",
  k: number,
  d: number,
): number {
  if (t === "full") return k * d * d;
  if (t === "tied") return d * d;
  if (t === "diag") return k * d;
  return k;
}

function cholSize(
  t: "full" | "tied" | "diag" | "spherical",
  k: number,
  d: number,
): number {
  if (t === "full") return k * d * d;
  if (t === "tied") return d * d;
  return 1;
}

export function fitGmm(
  exports: EngineExports,
  X: number[],
  nFeatures: number,
  options: {
    nComponents?: number;
    covarianceType?: "full" | "tied" | "diag" | "spherical";
    tol?: number;
    regCovar?: number;
    maxIter?: number;
    nInit?: number;
    initParams?: "kmeans" | "random";
    seed?: bigint;
  } = {},
): GmmFitResult {
  const n = X.length / nFeatures;
  if (!Number.isInteger(n) || n < 1) throw new Error("X shape");
  const k = options.nComponents ?? FACTORY_GMM.nComponents;
  const covarianceType = options.covarianceType ?? FACTORY_GMM.covarianceType;
  const tol = options.tol ?? FACTORY_GMM.tol;
  const regCovar = options.regCovar ?? FACTORY_GMM.regCovar;
  const maxIter = options.maxIter ?? FACTORY_GMM.maxIter;
  const nInit = options.nInit ?? FACTORY_GMM.nInit;
  const initParams = options.initParams ?? FACTORY_GMM.initParams;
  const seed = options.seed ?? FACTORY_GMM.seed;
  const d = nFeatures;

  seedPrng(exports, seed);
  selectStream(exports, "model");

  const xPtr = alloc(exports, X.length * 8);
  writeF64(exports, xPtr, X);
  const resp = alloc(exports, n * k * 8);
  const weights = alloc(exports, k * 8);
  const means = alloc(exports, k * d * 8);
  const covN = covSize(covarianceType, k, d);
  const cov = alloc(exports, covN * 8);
  const chol = alloc(exports, Math.max(cholSize(covarianceType, k, d), 1) * 8);
  const nk = alloc(exports, k * 8);
  const scratch = alloc(exports, Math.max(2 * d, 2) * 8);
  // k-means init: centers (k·d f64), labels (n i32), inertia, nIter, then kmeansFit's own scratch.
  const kmScratch = alloc(exports, k * d * 8 + n * 4 + 16 + kmeansScratchBytes(n, k, d) + 64);
  const bestBuf = alloc(exports, (k + k * d + covN + n * k) * 8);
  const outLl = alloc(exports, 8);
  const outNIter = alloc(exports, 8);
  const outConv = alloc(exports, 4);

  const rc = exports.gmmFit(
    xPtr,
    n,
    d,
    k,
    covTypeId(covarianceType),
    tol,
    regCovar,
    maxIter,
    nInit,
    initParams === "random" ? 1 : 0,
    resp,
    weights,
    means,
    cov,
    chol,
    nk,
    scratch,
    kmScratch,
    bestBuf,
    outLl,
    outNIter,
    outConv,
  );
  if (rc === -4 || rc === -5) throw new Error("Gaussian mixture: a covariance matrix is singular (for example a constant feature, or a component with too few rows): use reg_covar > 0.");
  if (rc !== 0) throw new GmmError(rc, "gmmFit");
  return {
    weights: Array.from(readF64(exports, weights, k)),
    means: Array.from(readF64(exports, means, k * d)),
    covariances: Array.from(readF64(exports, cov, covN)),
    responsibilities: Array.from(readF64(exports, resp, n * k)),
    nComponents: k,
    nFeatures: d,
    covarianceType,
    lowerBound: readF64(exports, outLl, 1)[0]!,
    nIter: readF64(exports, outNIter, 1)[0]!,
    converged: readI32(exports, outConv, 1)[0]! !== 0,
  };
}

export function predictGmm(
  exports: EngineExports,
  X: number[],
  fit: GmmFitResult,
): { labels: number[]; proba: number[] } {
  const m = X.length / fit.nFeatures;
  if (!Number.isInteger(m)) throw new Error("X shape");
  const k = fit.nComponents;
  const d = fit.nFeatures;
  const xPtr = alloc(exports, Math.max(X.length, 1) * 8);
  if (X.length) writeF64(exports, xPtr, X);
  const weights = alloc(exports, k * 8);
  writeF64(exports, weights, fit.weights);
  const means = alloc(exports, k * d * 8);
  writeF64(exports, means, fit.means);
  const cov = alloc(exports, fit.covariances.length * 8);
  writeF64(exports, cov, fit.covariances);
  const chol = alloc(
    exports,
    Math.max(cholSize(fit.covarianceType, k, d), 1) * 8,
  );
  const scratch = alloc(exports, Math.max(2 * d, 2) * 8);
  const logProb = alloc(exports, Math.max(m * k, 1) * 8);
  const labels = alloc(exports, Math.max(m, 1) * 4);
  const proba = alloc(exports, Math.max(m * k, 1) * 8);
  const rc = exports.gmmPredict(
    xPtr,
    m,
    d,
    k,
    covTypeId(fit.covarianceType),
    weights,
    means,
    cov,
    chol,
    scratch,
    logProb,
    labels,
    proba,
  );
  if (rc !== 0) throw new GmmError(rc, "gmmPredict");
  return {
    labels: Array.from(readI32(exports, labels, m)),
    proba: Array.from(readF64(exports, proba, m * k)),
  };
}
