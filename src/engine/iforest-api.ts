/**
 * Host wrappers for Wasm Isolation Forest. No JS numerical fallback.
 */

import type { EngineExports } from "./types";
import { alloc, readF64, readI32, writeF64, writeI32, writeTreeNodes } from "./memory";
import { seedPrng, selectStream } from "./api";

export class IForestError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(`Wasm IsolationForest ${label} failed with code ${code}`);
    this.name = "IForestError";
  }
}

export const FACTORY_IFOREST = {
  nEstimators: 100,
  maxSamples: "auto" as "auto" | number,
  contamination: "auto" as "auto" | number,
  bootstrap: false,
  seed: 0n,
} as const;

export interface IForestFitResult {
  scores: number[];
  offset: number;
  maxSamples: number;
  nEstimators: number;
  nFeatures: number;
  /** Opaque forest bytes for score/predict (node pool + roots). */
  nodes: number[];
  treeRoots: number[];
  nodeCount: number;
  predictions: number[];
}

const NODE_STRIDE_F64 = 3; // 24 bytes = 3 f64 slots for host copies

export function fitIsolationForest(
  exports: EngineExports,
  X: number[],
  nFeatures: number,
  options: {
    nEstimators?: number;
    maxSamples?: "auto" | number;
    contamination?: "auto" | number;
    bootstrap?: boolean;
    seed?: bigint;
    /** Features per tree: ≤ 1 fraction, > 1 count (sklearn max_features); default all. */
    maxFeatures?: number;
  } = {},
): IForestFitResult {
  const n = X.length / nFeatures;
  if (!Number.isInteger(n) || n < 1) throw new Error("X shape");
  const nEstimators = options.nEstimators ?? FACTORY_IFOREST.nEstimators;
  const bootstrap = options.bootstrap ?? FACTORY_IFOREST.bootstrap;
  const seed = options.seed ?? FACTORY_IFOREST.seed;
  let maxSamplesArg = 0;
  if (options.maxSamples !== undefined && options.maxSamples !== "auto") {
    // ≤ 1: a share of the rows (scikit-learn: int(share · n)); above: a number of rows.
    maxSamplesArg = options.maxSamples <= 1 ? Math.max(1, Math.floor(options.maxSamples * n)) : Math.floor(options.maxSamples);
  }
  let contamination = -1;
  if (
    options.contamination !== undefined &&
    options.contamination !== "auto"
  ) {
    contamination = options.contamination;
  }

  seedPrng(exports, seed);
  selectStream(exports, "model");

  const maxSamplesGuess =
    maxSamplesArg > 0 ? Math.min(maxSamplesArg, n) : Math.min(256, n);
  const maxNodes = Math.max(nEstimators * 2 * maxSamplesGuess + 8, 64);

  const xPtr = alloc(exports, X.length * 8);
  writeF64(exports, xPtr, X);
  const sampleBuf = alloc(exports, Math.max(n * 8, n * 4));
  const nodes = alloc(exports, maxNodes * 24);
  const treeRoots = alloc(exports, nEstimators * 4);
  const tmpRoot = alloc(exports, 4);
  const outScores = alloc(exports, n * 8);
  const outOffset = alloc(exports, 8);
  const outMaxSamples = alloc(exports, 4);
  const outNodeCount = alloc(exports, 4);

  let kFeat = 0;
  if (options.maxFeatures !== undefined) {
    const f = options.maxFeatures;
    if (!(f > 0)) throw new Error("maxFeatures must be > 0");
    kFeat = f <= 1 ? Math.max(1, Math.floor(f * nFeatures)) : Math.min(nFeatures, Math.floor(f));
  }
  exports.iforestSetMaxFeatures(kFeat >= nFeatures ? 0 : kFeat, kFeat ? alloc(exports, nFeatures * 4) : 0);
  const rc = exports.iforestFit(
    xPtr,
    n,
    nFeatures,
    nEstimators,
    maxSamplesArg,
    contamination,
    bootstrap ? 1 : 0,
    sampleBuf,
    nodes,
    maxNodes,
    treeRoots,
    tmpRoot,
    outScores,
    outOffset,
    outMaxSamples,
    outNodeCount,
  );
  exports.iforestSetMaxFeatures(0, 0);
  if (rc !== 0) throw new IForestError(rc, "fit");

  const nodeCount = readI32(exports, outNodeCount, 1)[0]!;
  const maxSamples = readI32(exports, outMaxSamples, 1)[0]!;
  const offset = readF64(exports, outOffset, 1)[0]!;
  const scores = Array.from(readF64(exports, outScores, n));
  const roots = Array.from(readI32(exports, treeRoots, nEstimators));

  // Copy node pool as f64 view for host-side re-upload on predict
  const nodeF64 = Array.from(readF64(exports, nodes, nodeCount * NODE_STRIDE_F64));

  const outDecision = alloc(exports, n * 8);
  const outPred = alloc(exports, n * 4);
  const rc2 = exports.iforestScore(
    xPtr,
    n,
    nFeatures,
    nEstimators,
    maxSamples,
    offset,
    nodes,
    treeRoots,
    outScores,
    outDecision,
    outPred,
  );
  if (rc2 !== 0) throw new IForestError(rc2, "score");

  return {
    scores,
    offset,
    maxSamples,
    nEstimators,
    nFeatures,
    nodes: nodeF64,
    treeRoots: roots,
    nodeCount,
    predictions: Array.from(readI32(exports, outPred, n)),
  };
}

export function scoreIsolationForest(
  exports: EngineExports,
  X: number[],
  fit: IForestFitResult,
): { scores: number[]; decision: number[]; predictions: number[] } {
  const m = X.length / fit.nFeatures;
  if (!Number.isInteger(m) || m < 0) throw new Error("X shape");
  const xPtr = alloc(exports, Math.max(X.length, 1) * 8);
  if (X.length) writeF64(exports, xPtr, X);
  const nodes = alloc(exports, Math.max(fit.nodeCount, 1) * 24);
  writeTreeNodes(exports, nodes, fit.nodes, 3);
  const treeRoots = alloc(exports, fit.nEstimators * 4);
  writeI32(exports, treeRoots, fit.treeRoots);
  const outScores = alloc(exports, Math.max(m, 1) * 8);
  const outDecision = alloc(exports, Math.max(m, 1) * 8);
  const outPred = alloc(exports, Math.max(m, 1) * 4);
  const rc = exports.iforestScore(
    xPtr,
    m,
    fit.nFeatures,
    fit.nEstimators,
    fit.maxSamples,
    fit.offset,
    nodes,
    treeRoots,
    outScores,
    outDecision,
    outPred,
  );
  if (rc !== 0) throw new IForestError(rc, "score");
  return {
    scores: Array.from(readF64(exports, outScores, m)),
    decision: Array.from(readF64(exports, outDecision, m)),
    predictions: Array.from(readI32(exports, outPred, m)),
  };
}
