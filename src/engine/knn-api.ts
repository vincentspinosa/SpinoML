/**
 * Host wrappers for Wasm KNN (A-KN). No JS numerical fallback.
 */

import type { EngineExports } from "./types";
import { alloc, readF64, writeF64, readI32 } from "./memory";

export class KnnError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(`Wasm KNN ${label} failed with code ${code}`);
    this.name = "KnnError";
  }
}

export type KnnAlgorithm = "brute" | "kd_tree" | "ball_tree" | "auto";

export const FACTORY_KNN = {
  nNeighbors: 5,
  weights: "uniform" as "uniform" | "distance",
  algorithm: "brute" as KnnAlgorithm, // sklearn factory is auto; SpinoML keeps brute default
  leafSize: 30,
  metric: "minkowski" as const,
  p: 2,
} as const;

const METRIC_MINKOWSKI = 2;
const METRIC_EUCLIDEAN = 0;

const ALG_ID: Record<KnnAlgorithm, number> = {
  brute: 0,
  kd_tree: 1,
  ball_tree: 2,
  auto: 3,
};

function weightMode(w: "uniform" | "distance"): number {
  return w === "distance" ? 1 : 0;
}

export type KnnMetric = "minkowski" | "euclidean" | "manhattan" | "chebyshev" | "cosine";

/** Kernel ids: 0 euclidean, 1 manhattan, 2 minkowski, 3 cosine, 4 chebyshev. */
function metricId(metric: KnnMetric, p: number): {
  id: number;
  p: number;
} {
  if (metric === "manhattan" || (metric === "minkowski" && p === 1)) return { id: 1, p: 1 };
  if (metric === "chebyshev") return { id: 4, p: Infinity };
  if (metric === "cosine") return { id: 3, p: 2 };
  if (metric === "euclidean" || (metric === "minkowski" && p === 2)) {
    return { id: METRIC_EUCLIDEAN, p: 2 };
  }
  return { id: METRIC_MINKOWSKI, p };
}

/** Cosine distance is not a metric for kd / ball trees: always brute force (same results). */
const algFor = (metric: KnnMetric | undefined, a: KnnAlgorithm | undefined): KnnAlgorithm | undefined => (metric === "cosine" ? "brute" : a);

function queryScratchBytes(
  exports: EngineExports,
  nTrain: number,
  nFeatures: number,
  k: number,
  algorithm: KnnAlgorithm,
  leafSize: number,
  metric: number,
  p: number,
): number {
  const alg = exports.knnResolveAlgorithm(
    ALG_ID[algorithm],
    nTrain,
    nFeatures,
    k,
    metric,
    p,
  );
  const brute = nTrain * 8 + nTrain * 4 + 64;
  if (alg === 0) return brute;
  const tree = exports.knnTreeScratchBytes(
    nTrain,
    nFeatures,
    k,
    leafSize,
    alg,
  );
  return Math.max(brute, tree);
}

export function knnRegressPredict(
  exports: EngineExports,
  Xtrain: number[],
  yTrain: number[],
  nFeatures: number,
  Xquery: number[],
  options: {
    nNeighbors?: number;
    weights?: "uniform" | "distance";
    metric?: KnnMetric;
    p?: number;
    algorithm?: KnnAlgorithm;
    leafSize?: number;
  } = {},
): number[] {
  const nTrain = yTrain.length;
  if (Xtrain.length !== nTrain * nFeatures) throw new Error("Xtrain shape");
  const mQuery = Xquery.length / nFeatures;
  if (!Number.isInteger(mQuery)) throw new Error("Xquery shape");
  const k = options.nNeighbors ?? FACTORY_KNN.nNeighbors;
  const algorithm = algFor(options.metric, options.algorithm) ?? FACTORY_KNN.algorithm;
  const leafSize = options.leafSize ?? FACTORY_KNN.leafSize;
  const { id, p } = metricId(
    options.metric ?? FACTORY_KNN.metric,
    options.p ?? FACTORY_KNN.p,
  );
  const xt = alloc(exports, Xtrain.length * 8);
  const yt = alloc(exports, nTrain * 8);
  const xq = alloc(exports, Xquery.length * 8);
  writeF64(exports, xt, Xtrain);
  writeF64(exports, yt, yTrain);
  writeF64(exports, xq, Xquery);
  const qBytes = queryScratchBytes(
    exports,
    nTrain,
    nFeatures,
    k,
    algorithm,
    leafSize,
    id,
    p,
  );
  const scratch = alloc(exports, k * 4 + k * 8 + qBytes);
  const out = alloc(exports, mQuery * 8);
  const rc = exports.knnRegress(
    xt,
    yt,
    nTrain,
    nFeatures,
    xq,
    mQuery,
    k,
    weightMode(options.weights ?? FACTORY_KNN.weights),
    id,
    p,
    ALG_ID[algorithm],
    leafSize,
    scratch,
    out,
  );
  if (rc !== 0) throw new KnnError(rc, "regress");
  return Array.from(readF64(exports, out, mQuery));
}

export interface KnnClassifyResult {
  pred: number[];
  probabilities: number[]; // m * nClasses
  tieFlags: number[];
}

export function knnClassifyPredict(
  exports: EngineExports,
  Xtrain: number[],
  yTrainClassIds: number[],
  nFeatures: number,
  nClasses: number,
  Xquery: number[],
  options: {
    nNeighbors?: number;
    weights?: "uniform" | "distance";
    metric?: KnnMetric;
    p?: number;
    algorithm?: KnnAlgorithm;
    leafSize?: number;
  } = {},
): KnnClassifyResult {
  const nTrain = yTrainClassIds.length;
  if (Xtrain.length !== nTrain * nFeatures) throw new Error("Xtrain shape");
  const mQuery = Xquery.length / nFeatures;
  if (!Number.isInteger(mQuery)) throw new Error("Xquery shape");
  const k = options.nNeighbors ?? FACTORY_KNN.nNeighbors;
  const algorithm = algFor(options.metric, options.algorithm) ?? FACTORY_KNN.algorithm;
  const leafSize = options.leafSize ?? FACTORY_KNN.leafSize;
  const { id, p } = metricId(
    options.metric ?? FACTORY_KNN.metric,
    options.p ?? FACTORY_KNN.p,
  );
  const xt = alloc(exports, Xtrain.length * 8);
  const yt = alloc(exports, nTrain * 8);
  const xq = alloc(exports, Xquery.length * 8);
  writeF64(exports, xt, Xtrain);
  writeF64(exports, yt, yTrainClassIds);
  writeF64(exports, xq, Xquery);
  const qBytes = queryScratchBytes(
    exports,
    nTrain,
    nFeatures,
    k,
    algorithm,
    leafSize,
    id,
    p,
  );
  const scratch = alloc(
    exports,
    k * 4 + k * 8 + nClasses * 8 + qBytes,
  );
  const outPred = alloc(exports, mQuery * 8);
  const outProbs = alloc(exports, mQuery * nClasses * 8);
  const outTie = alloc(exports, mQuery * 4);
  const rc = exports.knnClassify(
    xt,
    yt,
    nTrain,
    nFeatures,
    xq,
    mQuery,
    k,
    nClasses,
    weightMode(options.weights ?? FACTORY_KNN.weights),
    id,
    p,
    ALG_ID[algorithm],
    leafSize,
    scratch,
    outPred,
    outProbs,
    outTie,
  );
  if (rc !== 0) throw new KnnError(rc, "classify");
  return {
    pred: Array.from(readF64(exports, outPred, mQuery)),
    probabilities: Array.from(readF64(exports, outProbs, mQuery * nClasses)),
    tieFlags: Array.from(readI32(exports, outTie, mQuery)),
  };
}

/** Neighbor indices/distances for one query (identity tests). */
export function knnQueryNeighbors(
  exports: EngineExports,
  Xtrain: number[],
  nFeatures: number,
  query: number[],
  options: {
    nNeighbors?: number;
    metric?: KnnMetric;
    p?: number;
    algorithm?: KnnAlgorithm;
    leafSize?: number;
  } = {},
): { indices: number[]; distances: number[] } {
  const nTrain = Xtrain.length / nFeatures;
  if (!Number.isInteger(nTrain)) throw new Error("Xtrain shape");
  const k = options.nNeighbors ?? FACTORY_KNN.nNeighbors;
  const algorithm = algFor(options.metric, options.algorithm) ?? FACTORY_KNN.algorithm;
  const leafSize = options.leafSize ?? FACTORY_KNN.leafSize;
  const { id, p } = metricId(
    options.metric ?? FACTORY_KNN.metric,
    options.p ?? FACTORY_KNN.p,
  );
  const xt = alloc(exports, Xtrain.length * 8);
  const xq = alloc(exports, query.length * 8);
  writeF64(exports, xt, Xtrain);
  writeF64(exports, xq, query);
  const qBytes = queryScratchBytes(
    exports,
    nTrain,
    nFeatures,
    k,
    algorithm,
    leafSize,
    id,
    p,
  );
  const scratch = alloc(exports, qBytes);
  const outIdx = alloc(exports, k * 4);
  const outDist = alloc(exports, k * 8);
  const rc = exports.knnQuery(
    xt,
    nTrain,
    nFeatures,
    xq,
    k,
    id,
    p,
    ALG_ID[algorithm],
    leafSize,
    scratch,
    outIdx,
    outDist,
  );
  if (rc !== 0) throw new KnnError(rc, "query");
  return {
    indices: Array.from(readI32(exports, outIdx, k)),
    distances: Array.from(readF64(exports, outDist, k)),
  };
}
