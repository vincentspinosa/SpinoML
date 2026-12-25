/**
 * Host wrappers for Wasm K-Means Lloyd (A-KM). No JS numerical fallback.
 */

import type { EngineExports } from "./types";
import { alloc, readF64, writeF64, readI32 } from "./memory";
import { seedPrng, selectStream } from "./api";

export class KMeansError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(`Wasm K-Means ${label} failed with code ${code}`);
    this.name = "KMeansError";
  }
}

/** Only Lloyd: Elkan (an exact acceleration, identical results) was removed. */
export type KMeansAlgorithm = "lloyd";

export const FACTORY_KMEANS = {
  nClusters: 8,
  init: "k-means++" as "k-means++" | "random",
  nInit: "auto" as "auto" | number,
  maxIter: 300,
  tol: 1e-4,
  algorithm: "lloyd" as KMeansAlgorithm,
  seed: 0n,
} as const;

export interface KMeansFitResult {
  centers: number[];
  labels: number[];
  inertia: number;
  nIter: number;
  nClusters: number;
  nFeatures: number;
  algorithm: KMeansAlgorithm;
}

function initId(init: "k-means++" | "random" | "given"): number {
  if (init === "random") return 1;
  if (init === "given") return 2;
  return 0;
}

function algId(algorithm: KMeansAlgorithm): number {
  if (algorithm !== "lloyd") {
    throw new Error(`Unknown K-Means algorithm: ${String(algorithm)}`);
  }
  return 0;
}

/** Scratch size for the Lloyd buffers (kernel layout keeps a fixed generous block). */
/** Scratch bytes kmeansFit needs for m rows, k clusters, n features (also used by GMM's k-means init). */
export function scratchBytes(m: number, k: number, n: number): number {
  // trialC + trialL + onceScratch + nIter
  const once =
    (m + k * n + k * k + m * k + 8 * k + 16) * 8 + (m + 2 * k) * 4;
  return (k * n) * 8 + m * 4 + once + 64;
}

export function fitKMeans(
  exports: EngineExports,
  X: number[],
  nFeatures: number,
  options: {
    nClusters?: number;
    init?: "k-means++" | "random";
    nInit?: "auto" | number;
    maxIter?: number;
    tol?: number;
    algorithm?: KMeansAlgorithm;
    seed?: bigint;
    /** Locked initial centers (scientific iteration tests vs sklearn). */
    centersInit?: number[];
  } = {},
): KMeansFitResult {
  const m = X.length / nFeatures;
  if (!Number.isInteger(m) || m < 1) throw new Error("X shape");
  const k = options.nClusters ?? FACTORY_KMEANS.nClusters;
  const init = options.centersInit
    ? ("given" as const)
    : (options.init ?? FACTORY_KMEANS.init);
  const maxIter = options.maxIter ?? FACTORY_KMEANS.maxIter;
  const tol = options.tol ?? FACTORY_KMEANS.tol;
  const algorithm = options.algorithm ?? FACTORY_KMEANS.algorithm;
  const seed = options.seed ?? FACTORY_KMEANS.seed;
  let nInit = 0; // auto
  if (options.nInit !== undefined && options.nInit !== "auto") {
    nInit = options.nInit;
  }
  if (options.centersInit) {
    if (options.centersInit.length !== k * nFeatures) {
      throw new Error("centersInit shape");
    }
    nInit = 1;
  }

  seedPrng(exports, seed);
  selectStream(exports, "model");

  const xPtr = alloc(exports, X.length * 8);
  writeF64(exports, xPtr, X);
  const scratch = alloc(exports, scratchBytes(m, k, nFeatures));
  const centers = alloc(exports, k * nFeatures * 8);
  if (options.centersInit) {
    writeF64(exports, centers, options.centersInit);
  }
  const labels = alloc(exports, m * 4);
  const inertia = alloc(exports, 8);
  const nIter = alloc(exports, 8);
  const rc = exports.kmeansFit(
    xPtr,
    m,
    nFeatures,
    k,
    initId(init),
    nInit,
    maxIter,
    tol,
    algId(algorithm),
    scratch,
    centers,
    labels,
    inertia,
    nIter,
  );
  if (rc !== 0) throw new KMeansError(rc, "fit");
  return {
    centers: Array.from(readF64(exports, centers, k * nFeatures)),
    labels: Array.from(readI32(exports, labels, m)),
    inertia: readF64(exports, inertia, 1)[0]!,
    nIter: readF64(exports, nIter, 1)[0]!,
    nClusters: k,
    nFeatures,
    algorithm,
  };
}

export function predictKMeans(
  exports: EngineExports,
  X: number[],
  fit: KMeansFitResult,
): number[] {
  const m = X.length / fit.nFeatures;
  if (!Number.isInteger(m)) throw new Error("X shape");
  const xPtr = alloc(exports, X.length * 8);
  const cPtr = alloc(exports, fit.centers.length * 8);
  const out = alloc(exports, m * 4);
  writeF64(exports, xPtr, X);
  writeF64(exports, cPtr, fit.centers);
  const rc = exports.kmeansPredict(
    xPtr,
    m,
    fit.nFeatures,
    fit.nClusters,
    cPtr,
    out,
  );
  if (rc !== 0) throw new KMeansError(rc, "predict");
  return Array.from(readI32(exports, out, m));
}
