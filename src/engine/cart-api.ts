/** Host wrappers for the Wasm trees of the random forests. No JS numerical fallback. */

import type { EngineExports } from "./types";
import { alloc, readF64, readI32, writeF64, writeI32, writeTreeNodes } from "./memory";
import { seedPrng, selectStream } from "./api";
import { computeClassWeightMultipliers } from "./class-weight-api";
import { checkpoint, chunkEnds, type FitProgress } from "../core/progress";

export class CartError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(`Wasm CART ${label} failed with code ${code}`);
    this.name = "CartError";
  }
}

export type TreeCriterion =
  | "squared_error"
  | "absolute_error"
  | "poisson"
  | "gini"
  | "entropy";
export type TreeSplitter = "best" | "random";

export const FACTORY_RF_REG = {
  nEstimators: 100,
  criterion: "squared_error" as const,
  splitter: "best" as const,
  maxDepth: null as number | null,
  minSamplesSplit: 2,
  minSamplesLeaf: 1,
  minImpurityDecrease: 0,
  maxFeatures: 1.0 as number | "sqrt" | "log2" | null,
  bootstrap: true,
  oobScore: false,
  ccpAlpha: 0,
  seed: 0n,
} as const;

export const FACTORY_RF_CLF = {
  nEstimators: 100,
  criterion: "gini" as "gini" | "entropy",
  splitter: "best" as const,
  maxDepth: null as number | null,
  minSamplesSplit: 2,
  minSamplesLeaf: 1,
  minImpurityDecrease: 0,
  maxFeatures: "sqrt" as number | "sqrt" | "log2" | null,
  bootstrap: true,
  oobScore: false,
  ccpAlpha: 0,
  seed: 0n,
} as const;

function criterionId(c: TreeCriterion): number {
  if (c === "squared_error") return 0;
  if (c === "absolute_error") return 3;
  if (c === "poisson") return 4;
  if (c === "entropy") return 2;
  return 1;
}

function splitterId(s: TreeSplitter): number {
  return s === "random" ? 1 : 0;
}

/** Wasm maxFeatMode: 0=all, -1=sqrt, -2=log2, >0 absolute count. */
export function maxFeatMode(
  maxFeatures: null | "sqrt" | "log2" | number,
  nFeatures: number,
): number {
  if (maxFeatures == null) return 0;
  if (maxFeatures === "sqrt") return -1;
  if (maxFeatures === "log2") return -2;
  if (typeof maxFeatures === "number") {
    if (maxFeatures > 0 && maxFeatures < 1) {
      return Math.max(1, Math.floor(maxFeatures * nFeatures));
    }
    if (maxFeatures === 1.0) return 0; // sklearn RF reg: 1.0 = all
    return Math.max(1, Math.floor(maxFeatures));
  }
  return 0;
}

export interface ForestFitResult {
  nodes: number[];
  nodeCount: number;
  treeRoots: number[];
  nEstimators: number;
  nFeatures: number;
  nClasses: number;
  criterion: number;
  classProbs: number[];
  /** Node impurities (all trees, packed like `nodes`): feature importances. */
  impurities?: number[];
  nodeWeights?: number[];
  oobScore?: number;
  oobPrediction?: number[];
}

function allocTreeWork(
  exports: EngineExports,
  n: number,
  nFeat: number,
  nClasses: number,
) {
  const sampleIdx = alloc(exports, n * 4);
  const featScratch = alloc(exports, nFeat * 4 + 16);
  /** f64 class-weight sums (nClasses); was i32 counts — weighted Gini/Entropy. */
  const wCounts = alloc(exports, Math.max(nClasses, 1) * 8);
  const leftIdx = alloc(exports, n * 4);
  const rightIdx = alloc(exports, (n + 4) * 4);
  const yScratch = alloc(exports, Math.max(n, nClasses, 1) * 8);
  const outRoot = alloc(exports, 4);
  const outNodeCount = alloc(exports, 4);
  return {
    sampleIdx,
    featScratch,
    wCounts,
    leftIdx,
    rightIdx,
    yScratch,
    outRoot,
    outNodeCount,
  };
}

/** Expand class_weight (+ optional sample_weight) → per-row weights (sklearn). */
export function expandTreeSampleWeights(
  y: number[],
  nClasses: number,
  sampleWeights: number[] | undefined,
  classWeight: Record<number, number> | "balanced" | undefined,
): number[] | undefined {
  if (sampleWeights == null && classWeight == null) return undefined;
  const n = y.length;
  if (sampleWeights != null && sampleWeights.length !== n) {
    throw new Error("sampleWeights length must match y");
  }
  const out = sampleWeights != null ? sampleWeights.slice() : new Array(n).fill(1);
  if (classWeight == null) return out;
  const classes = Array.from({ length: nClasses }, (_, i) => i);
  const mult = computeClassWeightMultipliers(classes, y, classWeight);
  for (let i = 0; i < n; i++) {
    const lab = y[i]!;
    if (!Number.isInteger(lab) || lab < 0 || lab >= nClasses) {
      throw new Error(`class_weight: label ${lab} not in 0..${nClasses - 1}`);
    }
    out[i] = out[i]! * mult[lab]!;
  }
  return out;
}

export function fitRandomForest(
  exports: EngineExports,
  X: number[],
  y: number[],
  nFeatures: number,
  options: {
    task: "regressor" | "classifier";
    nEstimators?: number;
    criterion?: TreeCriterion;
    splitter?: TreeSplitter;
    maxDepth?: number | null;
    minSamplesSplit?: number;
    minSamplesLeaf?: number;
    minImpurityDecrease?: number;
    maxFeatures?: null | "sqrt" | "log2" | number;
    bootstrap?: boolean;
    oobScore?: boolean;
    ccpAlpha?: number;
    /** Trees are built in chunks with progress / cancel between them. */
    progress?: FitProgress;
    nClasses?: number;
    seed?: bigint;
    sampleWeights?: number[];
    /** balanced_subsample: "balanced" recomputed on each bootstrap sample. */
    classWeight?: Record<number, number> | "balanced" | "balanced_subsample";
    maxLeafNodes?: number | null;
    minWeightFractionLeaf?: number;
    /** Rows drawn per tree: ≤ 1 fraction of n, > 1 count (bootstrap only). */
    maxSamples?: number | null;
  },
): ForestFitResult {
  const n = X.length / nFeatures;
  if (!Number.isInteger(n) || n !== y.length) throw new Error("X/y shape");
  const isClf = options.task === "classifier";
  const nEstimators =
    options.nEstimators ??
    (isClf ? FACTORY_RF_CLF.nEstimators : FACTORY_RF_REG.nEstimators);
  const criterion =
    options.criterion ?? (isClf ? "gini" : "squared_error");
  if (criterion === "poisson") {
    if (y.some((v) => v < 0)) throw new Error("The Poisson criterion needs a target without negative values.");
    if (!(y.reduce((a, b) => a + b, 0) > 0)) throw new Error("The Poisson criterion needs a target whose sum is positive.");
  }
  const splitter = options.splitter ?? "best";
  const maxDepth =
    options.maxDepth === undefined || options.maxDepth === null
      ? -1
      : options.maxDepth;
  const minSamplesSplit = options.minSamplesSplit ?? 2;
  const minSamplesLeaf = options.minSamplesLeaf ?? 1;
  const minImpurityDecrease = options.minImpurityDecrease ?? 0;
  const maxFeatures =
    options.maxFeatures === undefined
      ? isClf
        ? "sqrt"
        : 1.0
      : options.maxFeatures;
  const bootstrap = options.bootstrap ?? true;
  const oobScore = options.oobScore ?? false;
  const ccpAlpha = options.ccpAlpha ?? 0;
  if (oobScore && !bootstrap) {
    throw new Error("oob_score requires bootstrap=true");
  }
  if (!isClf && options.classWeight != null) {
    throw new Error("class_weight is classifier-only");
  }
  const nClasses = isClf ? (options.nClasses ?? 0) : 0;
  if (isClf && nClasses < 2) throw new Error("nClasses >= 2 required");
  const seed = options.seed ?? 0n;
  const balancedSub = options.classWeight === "balanced_subsample";
  const expanded = expandTreeSampleWeights(
    y,
    nClasses,
    options.sampleWeights,
    isClf && !balancedSub ? (options.classWeight as Record<number, number> | "balanced" | undefined) : undefined,
  );
  if (
    (expanded != null || balancedSub) &&
    (criterion === "absolute_error" || criterion === "poisson")
  ) {
    throw new Error(`The rows have weights, and a forest reads them with criterion: "squared_error" only (got "${criterion}").`);
  }
  if ((expanded != null || balancedSub) && ccpAlpha > 0) {
    throw new Error("The rows have weights, and a forest with weights is not pruned: ccpAlpha must be 0.");
  }
  let maxSamples = 0;
  if (options.maxSamples != null) {
    if (!bootstrap) throw new Error("maxSamples needs bootstrap=true");
    const f = options.maxSamples;
    if (!(f > 0)) throw new Error("maxSamples must be > 0");
    maxSamples = f <= 1 ? Math.max(1, Math.round(f * n)) : Math.min(n, Math.floor(f));
  }

  seedPrng(exports, seed);
  selectStream(exports, "model");

  // Two nodes at most for each leaf of a tree. A leaf holds minSamplesLeaf of the rows drawn, and the other settings may allow fewer leaves.
  const leaves = Math.min(Math.floor((maxSamples || n) / Math.max(1, minSamplesLeaf)), maxDepth < 0 ? Infinity : 2 ** maxDepth, options.maxLeafNodes || Infinity);
  const treeNodes = Math.max(2 * leaves, 8);
  const w = allocTreeWork(exports, n, nFeatures, Math.max(nClasses, 1));
  const treeRoots = alloc(exports, nEstimators * 4);
  const oobSeen = alloc(exports, n * 4);
  const oobCount = alloc(exports, n * 4);
  const oobSum = alloc(exports, (isClf ? n * nClasses : n) * 8);
  const oobPred = alloc(exports, n * 8);
  const outOobScore = alloc(exports, 8);
  const xPtr = alloc(exports, X.length * 8);
  const yPtr = alloc(exports, y.length * 8);
  writeF64(exports, xPtr, X);
  writeF64(exports, yPtr, y);
  let wPtr = 0;
  if (expanded != null) {
    wPtr = alloc(exports, n * 8);
    writeF64(exports, wPtr, expanded);
  }

  const treeWPtr = balancedSub ? alloc(exports, n * 8) : 0;
  exports.forestSetPruneScratch(ccpAlpha > 0 ? alloc(exports, treeNodes * 44) : 0, treeNodes);
  // The lists of nodes come last, and their size follows the trees: what all the trees could have is up to ten times what they use.
  const listsAt = exports.heapMark() >>> 0;
  const widths = [4, isClf ? nClasses : 0, 1, 1]; // f64 per node: the node, its class probabilities, its impurity, its weight.
  let lists = [0, 0, 0, 0];
  let maxNodes = 0;
  const makeRoom = (used: number, done: number, trees: number): void => {
    const next = trees * treeNodes;
    if (used + next <= maxNodes) return;
    const kept = lists.map((ptr, k) => new Uint8Array(exports.memory.buffer, ptr, used * widths[k]! * 8).slice());
    exports.heapReset(listsAt);
    // For all the trees, from the size of those that are done: a forest too large for the engine is refused early.
    maxNodes = Math.min(nEstimators * treeNodes, Math.ceil(done ? (1.1 * used * nEstimators) / done : 0) + next);
    lists = widths.map((width) => (width ? alloc(exports, maxNodes * width * 8) : 0));
    kept.forEach((bytes, k) => new Uint8Array(exports.memory.buffer, lists[k]!, bytes.length).set(bytes));
    const optRc = exports.cartSetOptions(lists[3]!, options.minWeightFractionLeaf ?? 0, options.maxLeafNodes ?? 0, maxSamples, treeWPtr);
    if (optRc !== 0) throw new CartError(optRc, "options (minWeightFractionLeaf in [0, 0.5], maxLeafNodes ≥ 2)");
  };
  let rc = 0;
  try {
  const call = () => exports.forestFit(
    xPtr,
    yPtr,
    n,
    nFeatures,
    nEstimators,
    criterionId(criterion),
    nClasses,
    maxDepth,
    minSamplesSplit,
    minSamplesLeaf,
    minImpurityDecrease,
    maxFeatMode(maxFeatures, nFeatures),
    bootstrap ? 1 : 0,
    splitterId(splitter),
    ccpAlpha,
    oobScore ? 1 : 0,
    w.sampleIdx,
    lists[0]!,
    maxNodes,
    lists[1]!,
    lists[2]!,
    w.featScratch,
    w.wCounts,
    w.leftIdx,
    w.rightIdx,
    w.yScratch,
    wPtr,
    treeRoots,
    w.outRoot,
    oobSeen,
    oobCount,
    oobSum,
    oobPred,
    outOobScore,
    w.outNodeCount,
  );
  // Chunks of trees, with more room for the nodes, progress and cancel between them (identical to one call).
  let start = 0;
  for (const end of chunkEnds(nEstimators)) {
    const cursor = start > 0 ? readI32(exports, w.outNodeCount, 1)[0]! : 0;
    makeRoom(cursor, start, end - start);
    const c = exports.forestSetChunk(start, end, cursor);
    if (c !== 0) throw new CartError(c, "forestSetChunk");
    rc = call();
    if (rc !== 0) break;
    start = end;
    checkpoint(options.progress, end, nEstimators);
  }
  } finally {
    exports.forestSetChunk(0, 0, 0);
    exports.cartSetOptions(0, 0, 0, 0, 0);
    exports.forestSetPruneScratch(0, 0);
  }
  if (rc !== 0) throw new CartError(rc, "forestFit");
  const nodeCount = readI32(exports, w.outNodeCount, 1)[0]!;
  const result: ForestFitResult = {
    nodes: Array.from(readF64(exports, lists[0]!, nodeCount * 4)),
    nodeCount,
    treeRoots: Array.from(readI32(exports, treeRoots, nEstimators)),
    nEstimators,
    nFeatures,
    nClasses,
    criterion: criterionId(criterion),
    classProbs: isClf
      ? Array.from(readF64(exports, lists[1]!, nodeCount * nClasses))
      : [],
    impurities: Array.from(readF64(exports, lists[2]!, nodeCount)),
    nodeWeights: Array.from(readF64(exports, lists[3]!, nodeCount)),
  };
  if (oobScore) {
    result.oobScore = readF64(exports, outOobScore, 1)[0]!;
    result.oobPrediction = Array.from(readF64(exports, oobPred, n));
  }
  return result;
}

export function predictRandomForest(
  exports: EngineExports,
  X: number[],
  fit: ForestFitResult,
): { predictions: number[]; proba?: number[] } {
  const m = X.length / fit.nFeatures;
  if (!Number.isInteger(m)) throw new Error("X shape");
  const xPtr = alloc(exports, Math.max(X.length, 1) * 8);
  if (X.length) writeF64(exports, xPtr, X);
  const nodes = alloc(exports, Math.max(fit.nodeCount, 1) * 32);
  writeTreeNodes(exports, nodes, fit.nodes, 4);
  const treeRoots = alloc(exports, fit.nEstimators * 4);
  writeI32(exports, treeRoots, fit.treeRoots);
  const out = alloc(exports, Math.max(m, 1) * 8);

  if (fit.nClasses >= 2) {
    const classProbs = alloc(exports, fit.nodeCount * fit.nClasses * 8);
    writeF64(exports, classProbs, fit.classProbs);
    const scratch = alloc(exports, fit.nClasses * 8);
    const outProba = alloc(exports, m * fit.nClasses * 8);
    const rc = exports.forestPredictClf(
      xPtr,
      m,
      fit.nFeatures,
      fit.nEstimators,
      fit.nClasses,
      nodes,
      treeRoots,
      classProbs,
      scratch,
      out,
      outProba,
    );
    if (rc !== 0) throw new CartError(rc, "forestPredictClf");
    return {
      predictions: Array.from(readF64(exports, out, m)),
      proba: Array.from(readF64(exports, outProba, m * fit.nClasses)),
    };
  }

  const rc = exports.forestPredictReg(
    xPtr,
    m,
    fit.nFeatures,
    fit.nEstimators,
    nodes,
    treeRoots,
    out,
  );
  if (rc !== 0) throw new CartError(rc, "forestPredictReg");
  return { predictions: Array.from(readF64(exports, out, m)) };
}
