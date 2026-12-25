/**
 * Host wrappers for Wasm agglomerative clustering (A-AG).
 * No JS numerical fallback.
 */

import type { EngineExports } from "./types";
import { alloc, writeF64, writeI32, readI32, readF64 } from "./memory";

export class AgglomerativeError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(`Wasm agglomerative ${label} failed with code ${code}`);
    this.name = "AgglomerativeError";
  }
}

export type AgglomerativeConnectivity = "none" | "kneighbors";

export const FACTORY_AGGLOMERATIVE = {
  nClusters: 2,
  linkage: "ward" as "ward" | "complete" | "average" | "single",
  metric: "euclidean" as const,
  distanceThreshold: null as number | null,
  connectivity: "none" as AgglomerativeConnectivity,
  nNeighbors: 10,
} as const;

const LINKAGE_ID = {
  ward: 0,
  complete: 1,
  average: 2,
  single: 3,
} as const;

export type AgglomerativeMetric = "euclidean" | "manhattan" | "cosine";
const METRIC_ID: Record<AgglomerativeMetric, number> = { euclidean: 0, manhattan: 1, cosine: 2 };

export interface AgglomerativeFitResult {
  labels: number[];
  /** (n−1)×2 when requested: surviving-slot pairs (the merged cluster keeps the first slot), not scipy node ids. */
  children: number[];
  distances: number[];
  nClusters: number;
  nSamples: number;
  connectivity: AgglomerativeConnectivity;
  nNeighbors: number;
}

export function fitAgglomerative(
  exports: EngineExports,
  X: number[],
  nFeatures: number,
  options: {
    nClusters?: number | null;
    linkage?: "ward" | "complete" | "average" | "single";
    distanceThreshold?: number | null;
    returnTree?: boolean;
    connectivity?: AgglomerativeConnectivity;
    nNeighbors?: number;
    /** Explicit n×n 0/1 adjacency (row-major); overrides connectivity mode. */
    connectivityMatrix?: number[];
    /** Distance for complete / average / single linkage (Ward is Euclidean). */
    metric?: AgglomerativeMetric;
  } = {},
): AgglomerativeFitResult {
  const n = X.length / nFeatures;
  if (!Number.isInteger(n) || n < 1) throw new Error("X shape");
  const linkage = options.linkage ?? FACTORY_AGGLOMERATIVE.linkage;
  const metric = options.metric ?? "euclidean";
  if (linkage === "ward" && metric !== "euclidean") {
    throw new Error("Ward linkage requires the Euclidean metric.");
  }
  const threshold = options.distanceThreshold ?? null;
  const useThreshold = threshold != null ? 1 : 0;
  let nClusters = options.nClusters ?? FACTORY_AGGLOMERATIVE.nClusters;
  if (useThreshold) {
    nClusters = 1;
  } else if (nClusters == null) {
    throw new Error("n_clusters required when distance_threshold is null");
  }

  const connectivityMode =
    options.connectivityMatrix != null
      ? ("none" as const) // explicit matrix; mode label unused for factory
      : (options.connectivity ?? FACTORY_AGGLOMERATIVE.connectivity);
  const nNeighbors = options.nNeighbors ?? FACTORY_AGGLOMERATIVE.nNeighbors;
  const useMatrix = options.connectivityMatrix != null;
  const useKnn = !useMatrix && connectivityMode === "kneighbors";
  const useConnectivity = useMatrix || useKnn ? 1 : 0;

  if (useKnn && (nNeighbors < 1 || nNeighbors >= n)) {
    throw new Error("n_neighbors must be in [1, n_samples)");
  }
  if (useMatrix && options.connectivityMatrix!.length !== n * n) {
    throw new Error("connectivityMatrix must be n×n");
  }

  const xPtr = alloc(exports, X.length * 8);
  writeF64(exports, xPtr, X);
  const dist = alloc(exports, n * n * 8);
  const size = alloc(exports, n * 4);
  const parent = alloc(exports, n * 4);
  const active = alloc(exports, n * 4);
  const labels = alloc(exports, n * 4);
  const returnTree = options.returnTree ?? false;
  const children = returnTree ? alloc(exports, Math.max(n - 1, 1) * 2 * 4) : 0;
  const distances = returnTree ? alloc(exports, Math.max(n - 1, 1) * 8) : 0;

  let connPtr = 0;
  let compScratch = 0;
  let stackScratch = 0;
  let moments = 0;
  if (useConnectivity) {
    connPtr = alloc(exports, n * n * 4);
    compScratch = alloc(exports, n * 4);
    stackScratch = alloc(exports, n * 4);
    if (linkage === "ward") {
      moments = alloc(exports, n * nFeatures * 8);
    }
    if (useMatrix) {
      writeI32(exports, connPtr, options.connectivityMatrix!);
    } else {
      const distScratch = alloc(exports, n * 8);
      const idxScratch = alloc(exports, n * 4);
      const rcKnn = exports.agglomerativeKNeighborsConnectivity(
        xPtr,
        n,
        nFeatures,
        nNeighbors,
        connPtr,
        distScratch,
        idxScratch,
      );
      if (rcKnn !== 0) {
        throw new AgglomerativeError(rcKnn, "kneighbors_connectivity");
      }
    }
  }

  exports.agglomerativeSetMetric(METRIC_ID[metric]);
  let rc: number;
  try {
    rc = exports.agglomerativeFit(
    xPtr,
    n,
    nFeatures,
    nClusters,
    LINKAGE_ID[linkage],
    useThreshold,
    threshold ?? 0,
    useConnectivity,
    connPtr,
    compScratch,
    stackScratch,
    moments,
    dist,
    size,
    parent,
    active,
    labels,
    children,
    distances,
  );
  } finally {
    exports.agglomerativeSetMetric(0);
  }
  if (rc !== 0) throw new AgglomerativeError(rc, "fit");
  const lab = Array.from(readI32(exports, labels, n));
  const unique = new Set(lab).size;
  return {
    labels: lab,
    children: returnTree
      ? Array.from(readI32(exports, children, (n - 1) * 2))
      : [],
    distances: returnTree
      ? Array.from(readF64(exports, distances, n - 1))
      : [],
    nClusters: unique,
    nSamples: n,
    connectivity: useMatrix
      ? "none"
      : connectivityMode === "kneighbors"
        ? "kneighbors"
        : "none",
    nNeighbors: useKnn ? nNeighbors : 0,
  };
}

/**
 * Cophenetic correlation of the full hierarchy (scipy.cluster.hierarchy.cophenet
 * on the same linkage and metric): how faithfully merge heights preserve the
 * pairwise distances (1 = perfectly).
 */
export function cophenetCorrelation(
  exports: EngineExports,
  X: number[],
  nFeatures: number,
  options: { linkage?: "ward" | "complete" | "average" | "single"; metric?: AgglomerativeMetric } = {},
): number {
  const n = X.length / nFeatures;
  const full = fitAgglomerative(exports, X, nFeatures, { ...options, nClusters: null, distanceThreshold: Infinity, returnTree: true });
  const xPtr = alloc(exports, X.length * 8);
  writeF64(exports, xPtr, X);
  // Kernel merges are pairs of surviving slots (the merged cluster keeps the
  // first slot): convert to scipy / sklearn node ids (merge k → node n + k).
  const nodeOf = Array.from({ length: n }, (_, i) => i);
  const ids: number[] = [];
  for (let k = 0; k < full.children.length / 2; k++) {
    const a = full.children[2 * k]!;
    const b = full.children[2 * k + 1]!;
    ids.push(nodeOf[a]!, nodeOf[b]!);
    nodeOf[a] = n + k;
  }
  const ch = alloc(exports, Math.max(1, ids.length) * 4);
  writeI32(exports, ch, ids);
  const h = alloc(exports, Math.max(1, full.distances.length) * 8);
  writeF64(exports, h, full.distances);
  const out = alloc(exports, 8);
  const rc = exports.cophenetCorrelation(xPtr, n, nFeatures, METRIC_ID[options.metric ?? "euclidean"], ch, h, alloc(exports, n * 5 * 4 + (n * (n - 1) / 2) * 8 + 16), out);
  if (rc !== 0) throw new AgglomerativeError(rc, "cophenetCorrelation");
  return readF64(exports, out, 1)[0]!;
}
