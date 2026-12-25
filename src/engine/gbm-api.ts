/**
 * Host wrappers for Wasm Gradient Boosting (A-GB). No JS numerical fallback.
 */

import type { EngineExports } from "./types";
import { neumaierSum } from "./api";
import { splitValidationIndices } from "./mlp-api";
import { logLossBinary, logLossMulticlass, mae, mse } from "./metrics-api";
import { alloc, readF64, readI32, writeF64, writeI32, writeTreeNodes } from "./memory";
import { seedPrng, selectStream } from "./api";
import { checkpoint, chunkEnds, type FitProgress } from "../core/progress";

export class GbmError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(`Wasm GBM ${label} failed with code ${code}`);
    this.name = "GbmError";
  }
}

export type GbmRegLoss =
  | "squared_error"
  | "huber"
  | "quantile"
  | "absolute_error";

export const FACTORY_GB_REG = {
  loss: "squared_error" as GbmRegLoss,
  learningRate: 0.1,
  nEstimators: 100,
  subsample: 1.0,
  criterion: "friedman_mse" as const,
  maxDepth: 3,
  minSamplesSplit: 2,
  minSamplesLeaf: 1,
  alpha: 0.9,
  warmStart: false,
  seed: 0n,
} as const;

export const FACTORY_GB_CLF = {
  loss: "log_loss" as const,
  learningRate: 0.1,
  nEstimators: 100,
  subsample: 1.0,
  criterion: "friedman_mse" as const,
  maxDepth: 3,
  minSamplesSplit: 2,
  minSamplesLeaf: 1,
  warmStart: false,
  seed: 0n,
} as const;

/** Totals → sum 1 (Wasm sum); null after a warm start (earlier stages not counted). */
function normalizeImportances(ex: EngineExports, raw: number[], warm: boolean): number[] | null {
  if (warm) return null;
  const total = neumaierSum(ex, raw);
  if (!(total > 0)) return raw.map(() => 0);
  const p = alloc(ex, raw.length * 8);
  writeF64(ex, p, raw);
  const t = alloc(ex, raw.length * 8);
  writeF64(ex, t, raw.map(() => total));
  const o = alloc(ex, raw.length * 8);
  ex.vecDiv(p, t, o, raw.length);
  return Array.from(readF64(ex, o, raw.length));
}

export interface GbmRegFitResult {
  /** Impurity importances (sklearn feature_importances_), when fitted from scratch. */
  importances?: number[];
  nEstimatorsFitted?: number;
  init: number;
  nodes: number[];
  nodeCount: number;
  treeRoots: number[];
  nEstimators: number;
  nFeatures: number;
  learningRate: number;
  loss: GbmRegLoss;
  alpha: number;
  stagedTrain: number[];
}

export interface GbmClfFitResult {
  importances?: number[];
  loss?: "log_loss" | "exponential";
  /** Stages kept by early stopping (= nEstimators otherwise). */
  nEstimatorsFitted?: number;
  init: number[];
  nodes: number[];
  nodeCount: number;
  treeRoots: number[];
  nEstimators: number;
  nFeatures: number;
  nClasses: number;
  learningRate: number;
  stagedTrain: number[];
}

function lossId(loss: GbmRegLoss): number {
  if (loss === "huber") return 1;
  if (loss === "quantile") return 2;
  if (loss === "absolute_error") return 3;
  return 0;
}

export function fitGbmRegressor(
  exports: EngineExports,
  X: number[],
  y: number[],
  nFeatures: number,
  options: {
    nEstimators?: number;
    learningRate?: number;
    maxDepth?: number;
    minSamplesSplit?: number;
    minSamplesLeaf?: number;
    subsample?: number;
    loss?: GbmRegLoss;
    alpha?: number;
    seed?: bigint;
    returnStaged?: boolean;
    /** Prior fit for warm_start; nEstimators must be >= previous.nEstimators. */
    previous?: GbmRegFitResult;
    /** Features examined per split: "sqrt", "log2", ≤ 1 fraction or > 1 count (default all). */
    maxFeatures?: null | "sqrt" | "log2" | number;
    /** A split must reduce the weighted squared error (÷ root weight) by at least this. */
    minImpurityDecrease?: number;
    sampleWeights?: number[];
    /** Early stopping: stop when the held-out loss has not improved by tol for this many stages. */
    nIterNoChange?: number | null;
    validationFraction?: number;
    tol?: number;
    /** Stages are fitted in chunks with progress / cancel between them. */
    progress?: FitProgress;
  } = {},
): GbmRegFitResult {
  if (options.nIterNoChange) return withEarlyStopping(exports, X, y, nFeatures, options, null) as GbmRegFitResult;
  const n = X.length / nFeatures;
  if (!Number.isInteger(n) || n !== y.length) throw new Error("X/y shape");
  const loss = options.loss ?? FACTORY_GB_REG.loss;
  const alpha = options.alpha ?? FACTORY_GB_REG.alpha;
  if (
    (loss === "huber" || loss === "quantile") &&
    (!(alpha > 0) || !(alpha < 1))
  ) {
    throw new Error("alpha must be in (0,1) for huber|quantile");
  }
  const nEstimators = options.nEstimators ?? FACTORY_GB_REG.nEstimators;
  const learningRate = options.learningRate ?? FACTORY_GB_REG.learningRate;
  const maxDepth = options.maxDepth ?? FACTORY_GB_REG.maxDepth;
  const minSamplesSplit =
    options.minSamplesSplit ?? FACTORY_GB_REG.minSamplesSplit;
  const minSamplesLeaf =
    options.minSamplesLeaf ?? FACTORY_GB_REG.minSamplesLeaf;
  const subsample = options.subsample ?? FACTORY_GB_REG.subsample;
  const seed = options.seed ?? FACTORY_GB_REG.seed;
  const returnStaged = options.returnStaged ?? true;
  const previous = options.previous;
  const startStage = previous ? previous.nEstimators : 0;
  if (previous) {
    if (previous.nFeatures !== nFeatures) throw new Error("warm_start nFeatures mismatch");
    if (previous.loss !== loss) throw new Error("warm_start loss mismatch");
    if (previous.alpha !== alpha) throw new Error("warm_start alpha mismatch");
    if (previous.learningRate !== learningRate) {
      throw new Error("warm_start learning_rate mismatch");
    }
    if (nEstimators < previous.nEstimators) {
      throw new Error("n_estimators must be >= previous for warm_start");
    }
  }

  seedPrng(exports, seed);
  selectStream(exports, "model");

  const maxNodes = Math.max(
    nEstimators * 2 ** (maxDepth + 1),
    nEstimators * 8,
    previous ? previous.nodeCount + (nEstimators - startStage) * 8 : 0,
  );
  const xPtr = alloc(exports, X.length * 8);
  const yPtr = alloc(exports, y.length * 8);
  writeF64(exports, xPtr, X);
  writeF64(exports, yPtr, y);
  const F = alloc(exports, n * 8);
  const residual = alloc(exports, n * 8);
  const work = alloc(exports, n * 8);
  const sampleIdx = alloc(exports, n * 4);
  const sortBuf = alloc(exports, n * 8 + 32); // node sort + merge scratch
  const nodes = alloc(exports, maxNodes * 32);
  const treeRoots = alloc(exports, nEstimators * 4);
  const tmpRoot = alloc(exports, 4);
  const stagedOut = returnStaged ? alloc(exports, n * nEstimators * 8) : 0;
  const outInit = alloc(exports, 8);
  const outNodeCount = alloc(exports, 4);

  let nodeCursor = 0;
  if (previous) {
    writeF64(exports, outInit, [previous.init]);
    writeTreeNodes(exports, nodes, previous.nodes, 4);
    writeI32(exports, treeRoots, previous.treeRoots);
    nodeCursor = previous.nodeCount;
    // Reconstruct F on training data from prior stages
    const priorPred = predictGbmRegressor(exports, X, previous);
    writeF64(exports, F, priorPred);
  }

  const impBuf = alloc(exports, nFeatures * 8);
  exports.gbmSetImportanceBuffer(impBuf, nFeatures);
  setOptions(exports, nFeatures, n, options, 0);
  let rc = 0;
  try {
  const call = (end: number, s0: number, cur: number) => exports.gbmFitReg(
    xPtr,
    yPtr,
    n,
    nFeatures,
    end,
    learningRate,
    maxDepth,
    minSamplesSplit,
    minSamplesLeaf,
    subsample,
    lossId(loss),
    alpha,
    s0,
    cur,
    F,
    residual,
    work,
    sampleIdx,
    sortBuf,
    nodes,
    maxNodes,
    treeRoots,
    tmpRoot,
    stagedOut,
    outInit,
    outNodeCount,
  );
  if (options.progress && nEstimators - startStage > 1) {
    // Stages in chunks with progress / cancel between them (identical to one call).
    let s0 = startStage;
    let cur = nodeCursor;
    for (const e of chunkEnds(nEstimators - startStage)) {
      const end = startStage + e;
      rc = call(end, s0, cur);
      if (rc !== 0) break;
      cur = readI32(exports, outNodeCount, 1)[0]!;
      s0 = end;
      checkpoint(options.progress, end, nEstimators);
    }
  } else rc = call(nEstimators, startStage, nodeCursor);
  } finally {
    exports.gbmSetImportanceBuffer(0, 0);
    exports.gbmSetOptions(0, 0, 0, 0, 0);
  }
  if (rc !== 0) throw new GbmError(rc, "gbmFitReg");
  const importances = normalizeImportances(exports, Array.from(readF64(exports, impBuf, nFeatures)), !!previous);
  const nodeCount = readI32(exports, outNodeCount, 1)[0]!;
  return {
    init: readF64(exports, outInit, 1)[0]!,
    nodes: Array.from(readF64(exports, nodes, nodeCount * 4)),
    nodeCount,
    treeRoots: Array.from(readI32(exports, treeRoots, nEstimators)),
    nEstimators,
    nFeatures,
    learningRate,
    loss,
    alpha,
    ...(importances ? { importances } : {}),
    stagedTrain: returnStaged
      ? Array.from(readF64(exports, stagedOut, n * nEstimators))
      : [],
  };
}

export function predictGbmRegressor(
  exports: EngineExports,
  X: number[],
  fit: GbmRegFitResult,
): number[] {
  const m = X.length / fit.nFeatures;
  if (!Number.isInteger(m)) throw new Error("X shape");
  const xPtr = alloc(exports, Math.max(X.length, 1) * 8);
  if (X.length) writeF64(exports, xPtr, X);
  const nodes = alloc(exports, Math.max(fit.nodeCount, 1) * 32);
  writeTreeNodes(exports, nodes, fit.nodes, 4);
  const treeRoots = alloc(exports, fit.nEstimators * 4);
  writeI32(exports, treeRoots, fit.treeRoots);
  const out = alloc(exports, Math.max(m, 1) * 8);
  const rc = exports.gbmPredictReg(
    xPtr,
    m,
    fit.nFeatures,
    fit.nEstimators,
    fit.learningRate,
    fit.init,
    nodes,
    treeRoots,
    out,
  );
  if (rc !== 0) throw new GbmError(rc, "gbmPredictReg");
  return Array.from(readF64(exports, out, m));
}

export function stagedPredictGbmRegressor(
  exports: EngineExports,
  X: number[],
  fit: GbmRegFitResult,
): number[][] {
  const m = X.length / fit.nFeatures;
  if (!Number.isInteger(m)) throw new Error("X shape");
  const xPtr = alloc(exports, Math.max(X.length, 1) * 8);
  if (X.length) writeF64(exports, xPtr, X);
  const nodes = alloc(exports, Math.max(fit.nodeCount, 1) * 32);
  writeTreeNodes(exports, nodes, fit.nodes, 4);
  const treeRoots = alloc(exports, fit.nEstimators * 4);
  writeI32(exports, treeRoots, fit.treeRoots);
  const out = alloc(exports, Math.max(m * fit.nEstimators, 1) * 8);
  const rc = exports.gbmStagedPredictReg(
    xPtr,
    m,
    fit.nFeatures,
    fit.nEstimators,
    fit.learningRate,
    fit.init,
    nodes,
    treeRoots,
    out,
  );
  if (rc !== 0) throw new GbmError(rc, "gbmStagedPredictReg");
  const flat = Array.from(readF64(exports, out, m * fit.nEstimators));
  const stages: number[][] = [];
  for (let t = 0; t < fit.nEstimators; t++) {
    stages.push(flat.slice(t * m, (t + 1) * m));
  }
  return stages;
}

export function fitGbmClassifier(
  exports: EngineExports,
  X: number[],
  y: number[],
  nFeatures: number,
  nClasses: number,
  options: {
    nEstimators?: number;
    learningRate?: number;
    maxDepth?: number;
    minSamplesSplit?: number;
    minSamplesLeaf?: number;
    subsample?: number;
    seed?: bigint;
    returnStaged?: boolean;
    previous?: GbmClfFitResult;
    /** Binary only: exponential loss (AdaBoost); default log_loss. */
    loss?: "log_loss" | "exponential";
    /** Features examined per split: "sqrt", "log2", ≤ 1 fraction or > 1 count (default all). */
    maxFeatures?: null | "sqrt" | "log2" | number;
    /** A split must reduce the weighted squared error (÷ root weight) by at least this. */
    minImpurityDecrease?: number;
    sampleWeights?: number[];
    /** Early stopping: stop when the held-out loss has not improved by tol for this many stages. */
    nIterNoChange?: number | null;
    validationFraction?: number;
    tol?: number;
    /** Stages are fitted in chunks with progress / cancel between them. */
    progress?: FitProgress;
  } = {},
): GbmClfFitResult {
  if (options.nIterNoChange) return withEarlyStopping(exports, X, y, nFeatures, options, nClasses) as GbmClfFitResult;
  const n = X.length / nFeatures;
  if (!Number.isInteger(n) || n !== y.length) throw new Error("X/y shape");
  if (nClasses < 2) throw new Error("nClasses >= 2");
  const nEstimators = options.nEstimators ?? FACTORY_GB_CLF.nEstimators;
  const learningRate = options.learningRate ?? FACTORY_GB_CLF.learningRate;
  const maxDepth = options.maxDepth ?? FACTORY_GB_CLF.maxDepth;
  const minSamplesSplit =
    options.minSamplesSplit ?? FACTORY_GB_CLF.minSamplesSplit;
  const minSamplesLeaf =
    options.minSamplesLeaf ?? FACTORY_GB_CLF.minSamplesLeaf;
  const subsample = options.subsample ?? FACTORY_GB_CLF.subsample;
  const seed = options.seed ?? FACTORY_GB_CLF.seed;
  const returnStaged = options.returnStaged ?? true;
  const previous = options.previous;
  const startStage = previous ? previous.nEstimators : 0;
  if (previous) {
    if (previous.nFeatures !== nFeatures || previous.nClasses !== nClasses) {
      throw new Error("warm_start shape mismatch");
    }
    if (previous.learningRate !== learningRate) {
      throw new Error("warm_start learning_rate mismatch");
    }
    if (nEstimators < previous.nEstimators) {
      throw new Error("n_estimators must be >= previous for warm_start");
    }
  }

  seedPrng(exports, seed);
  selectStream(exports, "model");

  const treesPerStage = nClasses === 2 ? 1 : nClasses;
  const maxNodes = Math.max(
    nEstimators * treesPerStage * 2 ** (maxDepth + 1),
    nEstimators * treesPerStage * 8,
    previous
      ? previous.nodeCount + (nEstimators - startStage) * treesPerStage * 8
      : 0,
  );
  const xPtr = alloc(exports, X.length * 8);
  const yPtr = alloc(exports, y.length * 8);
  writeF64(exports, xPtr, X);
  writeF64(exports, yPtr, y);
  const F = alloc(exports, n * (nClasses === 2 ? 1 : nClasses) * 8);
  const residual = alloc(exports, n * 8);
  const hess = alloc(exports, n * 8);
  const probs = alloc(exports, n * nClasses * 8);
  const sampleIdx = alloc(exports, n * 4);
  const sortBuf = alloc(exports, n * 8 + 32); // node sort + merge scratch
  const nodes = alloc(exports, maxNodes * 32);
  const treeRoots = alloc(exports, nEstimators * treesPerStage * 4);
  const tmpRoot = alloc(exports, 4);
  const stagedPred = returnStaged ? alloc(exports, n * nEstimators * 8) : 0;
  const outInit = alloc(exports, nClasses * 8);
  const outNodeCount = alloc(exports, 4);

  let nodeCursor = 0;
  if (previous) {
    writeF64(exports, outInit, previous.init);
    writeTreeNodes(exports, nodes, previous.nodes, 4);
    writeI32(exports, treeRoots, previous.treeRoots);
    nodeCursor = previous.nodeCount;
    // Reconstruct raw margins F via staged path: re-run predict internals
    // For binary: F = init + sum ν·h; for multiclass store full F matrix.
    reconstructClfMargins(exports, X, previous, F);
  }

  const impBuf = alloc(exports, nFeatures * 8);
  exports.gbmSetImportanceBuffer(impBuf, nFeatures);
  setOptions(exports, nFeatures, n, options, options.loss === "exponential" ? 1 : 0);
  let rc = 0;
  try {
  const call = (end: number, s0: number, cur: number) => exports.gbmFitClf(
    xPtr,
    yPtr,
    n,
    nFeatures,
    nClasses,
    end,
    learningRate,
    maxDepth,
    minSamplesSplit,
    minSamplesLeaf,
    subsample,
    s0,
    cur,
    F,
    residual,
    hess,
    probs,
    sampleIdx,
    sortBuf,
    nodes,
    maxNodes,
    treeRoots,
    tmpRoot,
    stagedPred,
    outInit,
    outNodeCount,
  );
  if (options.progress && nEstimators - startStage > 1) {
    // Stages in chunks with progress / cancel between them (identical to one call).
    let s0 = startStage;
    let cur = nodeCursor;
    for (const e of chunkEnds(nEstimators - startStage)) {
      const end = startStage + e;
      rc = call(end, s0, cur);
      if (rc !== 0) break;
      cur = readI32(exports, outNodeCount, 1)[0]!;
      s0 = end;
      checkpoint(options.progress, end, nEstimators);
    }
  } else rc = call(nEstimators, startStage, nodeCursor);
  } finally {
    exports.gbmSetImportanceBuffer(0, 0);
    exports.gbmSetOptions(0, 0, 0, 0, 0);
  }
  if (rc !== 0) throw new GbmError(rc, "gbmFitClf");
  const importances = normalizeImportances(exports, Array.from(readF64(exports, impBuf, nFeatures)), !!previous);
  const nodeCount = readI32(exports, outNodeCount, 1)[0]!;
  return {
    init: Array.from(readF64(exports, outInit, nClasses === 2 ? 1 : nClasses)),
    nodes: Array.from(readF64(exports, nodes, nodeCount * 4)),
    nodeCount,
    treeRoots: Array.from(
      readI32(exports, treeRoots, nEstimators * treesPerStage),
    ),
    nEstimators,
    nFeatures,
    nClasses,
    learningRate,
    ...(importances ? { importances } : {}),
    ...(options.loss === "exponential" ? { loss: "exponential" as const } : {}),
    stagedTrain: returnStaged
      ? Array.from(readF64(exports, stagedPred, n * nEstimators))
      : [],
  };
}

/**
 * Reconstruct raw margins F for classifier warm_start (Wasm tree walk on host).
 * Binary: F_i = init + Σ ν·h_t; multiclass: F_{i,k} = init_k + Σ ν·h_{t,k}.
 * Structural walk only — no numerical fallback for training.
 */
function reconstructClfMargins(
  exports: EngineExports,
  X: number[],
  fit: GbmClfFitResult,
  F: number,
): void {
  const n = X.length / fit.nFeatures;
  const mem = exports.memory;
  const nodesPtr = alloc(exports, Math.max(fit.nodeCount, 1) * 32);
  writeTreeNodes(exports, nodesPtr, fit.nodes, 4);
  const xWalk = alloc(exports, X.length * 8);
  writeF64(exports, xWalk, X);

  function leafVal(root: number, row: number): number {
    let node = root;
    const i32 = new Int32Array(mem.buffer, nodesPtr, fit.nodeCount * 8);
    const f64 = new Float64Array(mem.buffer, nodesPtr, fit.nodeCount * 4);
    const x = new Float64Array(mem.buffer, xWalk, X.length);
    while (true) {
      const base = node * 8;
      const feat = i32[base]!;
      if (feat < 0) return f64[node * 4 + 3]!;
      const thr = f64[node * 4 + 2]!;
      const left = i32[base + 1]!;
      const right = i32[base + 2]!;
      if (x[row * fit.nFeatures + feat]! <= thr) node = left;
      else node = right;
    }
  }

  const margins =
    fit.nClasses === 2
      ? new Float64Array(n)
      : new Float64Array(n * fit.nClasses);
  if (fit.nClasses === 2) {
    for (let i = 0; i < n; i++) {
      let f = fit.init[0]!;
      for (let t = 0; t < fit.nEstimators; t++) {
        f += fit.learningRate * leafVal(fit.treeRoots[t]!, i);
      }
      margins[i] = f;
    }
  } else {
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < fit.nClasses; c++) {
        let f = fit.init[c]!;
        for (let t = 0; t < fit.nEstimators; t++) {
          f +=
            fit.learningRate *
            leafVal(fit.treeRoots[t * fit.nClasses + c]!, i);
        }
        margins[i * fit.nClasses + c] = f;
      }
    }
  }
  writeF64(exports, F, Array.from(margins));
}

export function predictGbmClassifier(
  exports: EngineExports,
  X: number[],
  fit: GbmClfFitResult,
): { predictions: number[]; proba: number[] } {
  const m = X.length / fit.nFeatures;
  if (!Number.isInteger(m)) throw new Error("X shape");
  const xPtr = alloc(exports, Math.max(X.length, 1) * 8);
  if (X.length) writeF64(exports, xPtr, X);
  const nodes = alloc(exports, Math.max(fit.nodeCount, 1) * 32);
  writeTreeNodes(exports, nodes, fit.nodes, 4);
  const treeRoots = alloc(exports, fit.treeRoots.length * 4);
  writeI32(exports, treeRoots, fit.treeRoots);
  const init = alloc(exports, fit.init.length * 8);
  writeF64(exports, init, fit.init);
  const scratch = alloc(exports, fit.nClasses * 8);
  const out = alloc(exports, Math.max(m, 1) * 8);
  const outProba = alloc(exports, Math.max(m * fit.nClasses, 1) * 8);
  exports.gbmSetOptions(0, 0, 0, 0, fit.loss === "exponential" ? 1 : 0);
  const rc = exports.gbmPredictClf(
    xPtr,
    m,
    fit.nFeatures,
    fit.nClasses,
    fit.nEstimators,
    fit.learningRate,
    init,
    nodes,
    treeRoots,
    scratch,
    out,
    outProba,
  );
  exports.gbmSetOptions(0, 0, 0, 0, 0);
  if (rc !== 0) throw new GbmError(rc, "gbmPredictClf");
  return {
    predictions: Array.from(readF64(exports, out, m)),
    proba: Array.from(readF64(exports, outProba, m * fit.nClasses)),
  };
}

export function stagedPredictGbmClassifier(
  exports: EngineExports,
  X: number[],
  fit: GbmClfFitResult,
): number[][] {
  const m = X.length / fit.nFeatures;
  if (!Number.isInteger(m)) throw new Error("X shape");
  const xPtr = alloc(exports, Math.max(X.length, 1) * 8);
  if (X.length) writeF64(exports, xPtr, X);
  const nodes = alloc(exports, Math.max(fit.nodeCount, 1) * 32);
  writeTreeNodes(exports, nodes, fit.nodes, 4);
  const treeRoots = alloc(exports, fit.treeRoots.length * 4);
  writeI32(exports, treeRoots, fit.treeRoots);
  const init = alloc(exports, fit.init.length * 8);
  writeF64(exports, init, fit.init);
  const scratch = alloc(exports, fit.nClasses * 8);
  const out = alloc(exports, Math.max(m * fit.nEstimators, 1) * 8);
  exports.gbmSetOptions(0, 0, 0, 0, fit.loss === "exponential" ? 1 : 0);
  const rc = exports.gbmStagedPredictClf(
    xPtr,
    m,
    fit.nFeatures,
    fit.nClasses,
    fit.nEstimators,
    fit.learningRate,
    init,
    nodes,
    treeRoots,
    scratch,
    out,
  );
  exports.gbmSetOptions(0, 0, 0, 0, 0);
  if (rc !== 0) throw new GbmError(rc, "gbmStagedPredictClf");
  const flat = Array.from(readF64(exports, out, m * fit.nEstimators));
  const stages: number[][] = [];
  for (let t = 0; t < fit.nEstimators; t++) {
    stages.push(flat.slice(t * m, (t + 1) * m));
  }
  return stages;
}

type CommonOpts = {
  maxFeatures?: null | "sqrt" | "log2" | number;
  minImpurityDecrease?: number;
  sampleWeights?: number[];
  nIterNoChange?: number | null;
  validationFraction?: number;
  tol?: number;
  loss?: string;
  seed?: bigint;
  nEstimators?: number;
};

/** max_features → feature count (sklearn: sqrt / log2 floor, fraction · n, count). */
function featureCount(maxFeatures: CommonOpts["maxFeatures"], n: number): number {
  if (maxFeatures == null) return 0;
  const k = maxFeatures === "sqrt" ? Math.floor(Math.sqrt(n)) : maxFeatures === "log2" ? Math.floor(Math.log2(n)) : maxFeatures <= 1 ? Math.floor(maxFeatures * n) : Math.floor(maxFeatures);
  return Math.min(n, Math.max(1, k));
}

function setOptions(ex: EngineExports, nFeatures: number, n: number, o: CommonOpts, exponential: number): void {
  let wPtr = 0;
  if (o.sampleWeights) {
    if (o.sampleWeights.length !== n) throw new Error("sampleWeights length must match y");
    wPtr = alloc(ex, n * 8);
    writeF64(ex, wPtr, o.sampleWeights);
  }
  const k = featureCount(o.maxFeatures, nFeatures);
  const rc = ex.gbmSetOptions(wPtr, k >= nFeatures ? 0 : k, k ? alloc(ex, nFeatures * 4) : 0, o.minImpurityDecrease ?? 0, exponential);
  if (rc !== 0) throw new GbmError(rc, "gbmSetOptions");
}

/**
 * sklearn n_iter_no_change: hold out validationFraction of the rows (seeded;
 * stratified for classification), fit all stages on the rest, then keep the
 * stages up to the first one whose held-out loss fails to beat any of the last
 * nIterNoChange losses by tol (that stage included, as sklearn). Truncating is
 * exact: later stages never change earlier ones.
 */
function withEarlyStopping(
  ex: EngineExports,
  X: number[],
  y: number[],
  nFeatures: number,
  o: CommonOpts & Record<string, unknown>,
  nClasses: number | null,
): GbmRegFitResult | GbmClfFitResult {
  const n = y.length;
  const frac = o.validationFraction ?? 0.1;
  const k = o.nIterNoChange!;
  const tol = o.tol ?? 1e-4;
  if (!(frac > 0 && frac < 1)) throw new Error("validationFraction must be in (0, 1)");
  if (nClasses === null && o.loss && o.loss !== "squared_error" && o.loss !== "absolute_error") {
    throw new Error("Early stopping supports the squared and absolute error losses.");
  }
  if (o.loss === "exponential") throw new Error("Early stopping is not available with the exponential loss.");
  const { trainIdx, valIdx } = splitValidationIndices(ex, n, frac, o.seed ?? 0n, nClasses !== null ? y : null);
  if (!valIdx.length) throw new Error("The validation part is empty.");
  const pick = (rows: number[]) => rows.flatMap((i) => X.slice(i * nFeatures, (i + 1) * nFeatures));
  const Xt = pick(trainIdx);
  const yt = trainIdx.map((i) => y[i]!);
  const Xv = pick(valIdx);
  const yv = valIdx.map((i) => y[i]!);
  const sub = { ...o, nIterNoChange: null, ...(o.sampleWeights ? { sampleWeights: trainIdx.map((i) => o.sampleWeights![i]!) } : {}) };
  const full = nClasses === null ? fitGbmRegressor(ex, Xt, yt, nFeatures, sub as never) : fitGbmClassifier(ex, Xt, yt, nFeatures, nClasses, sub as never);
  const perStage = full.treeRoots.length / full.nEstimators;
  const truncated = (s: number) => ({ ...full, nEstimators: s, treeRoots: full.treeRoots.slice(0, s * perStage) });
  const lossAt = (s: number): number => {
    if (nClasses === null) {
      const p = predictGbmRegressor(ex, Xv, truncated(s) as GbmRegFitResult);
      return o.loss === "absolute_error" ? mae(ex, yv, p).value : 0.5 * mse(ex, yv, p).value;
    }
    const pr = predictGbmClassifier(ex, Xv, truncated(s) as GbmClfFitResult).proba;
    return nClasses === 2 ? logLossBinary(ex, yv, yv.map((_, i) => pr[2 * i + 1]!)) : logLossMulticlass(ex, yv, pr, nClasses);
  };
  const hist = new Array<number>(k).fill(Infinity);
  let stages = full.nEstimators;
  for (let i = 0; i < full.nEstimators; i++) {
    const v = lossAt(i + 1);
    if (hist.some((h) => v + tol < h)) hist[i % k] = v;
    else {
      stages = i + 1;
      break;
    }
  }
  const out: GbmRegFitResult | GbmClfFitResult = { ...truncated(stages), nEstimatorsFitted: stages };
  // Importances were accumulated over every fitted stage: only valid when none were cut.
  if (stages < full.nEstimators) delete out.importances;
  return out;
}
