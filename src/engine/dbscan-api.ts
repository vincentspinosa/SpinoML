/**
 * Host wrappers for Wasm DBSCAN (A-DB). No JS numerical fallback.
 */

import type { EngineExports } from "./types";
import { alloc, readI32, writeF64 } from "./memory";

export class DbscanError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(`Wasm DBSCAN ${label} failed with code ${code}`);
    this.name = "DbscanError";
  }
}

export const FACTORY_DBSCAN = {
  eps: 0.5,
  minSamples: 5,
  metric: "euclidean" as "euclidean" | "manhattan" | "minkowski",
  p: 2,
  algorithm: "brute" as const,
} as const;

export interface DbscanFitResult {
  labels: number[];
  coreSampleMask: boolean[];
  nFeatures: number;
  nCoreSamples: number;
}

function metricId(metric: "euclidean" | "manhattan" | "minkowski"): number {
  if (metric === "manhattan") return 1;
  if (metric === "minkowski") return 2;
  return 0;
}

export function fitDbscan(
  exports: EngineExports,
  X: number[],
  nFeatures: number,
  options: {
    eps?: number;
    minSamples?: number;
    metric?: "euclidean" | "manhattan" | "minkowski";
    p?: number;
  } = {},
): DbscanFitResult {
  const n = X.length / nFeatures;
  if (!Number.isInteger(n) || n < 1) throw new Error("X shape");
  const eps = options.eps ?? FACTORY_DBSCAN.eps;
  const minSamples = options.minSamples ?? FACTORY_DBSCAN.minSamples;
  const metric = options.metric ?? FACTORY_DBSCAN.metric;
  const p = options.p ?? FACTORY_DBSCAN.p;

  const xPtr = alloc(exports, X.length * 8);
  writeF64(exports, xPtr, X);
  const neigh = alloc(exports, n * n * 4);
  const counts = alloc(exports, n * 4);
  const isCore = alloc(exports, n * 4);
  const stack = alloc(exports, n * 4);
  const distTmp = alloc(exports, 8);
  const labels = alloc(exports, n * 4);
  const coreMask = alloc(exports, n * 4);

  const rc = exports.dbscanFit(
    xPtr,
    n,
    nFeatures,
    eps,
    minSamples,
    metricId(metric),
    p,
    neigh,
    counts,
    isCore,
    stack,
    distTmp,
    labels,
    coreMask,
  );
  if (rc !== 0) throw new DbscanError(rc, "fit");
  const lab = Array.from(readI32(exports, labels, n));
  const mask = Array.from(readI32(exports, coreMask, n)).map((v) => v !== 0);
  return {
    labels: lab,
    coreSampleMask: mask,
    nFeatures,
    nCoreSamples: mask.filter(Boolean).length,
  };
}
