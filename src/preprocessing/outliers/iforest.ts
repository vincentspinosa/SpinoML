/**
 * Isolation Forest as a preprocessing outlier detector (P-27).
 * Same Wasm implementation as registry Isolation Forest (A-IF / entry 23).
 * Scores follow A-IF-02. Predictive pipelines must fit on training rows only.
 */

import type { EngineExports } from "../../engine/types";
import {
  fitIsolationForest,
  scoreIsolationForest,
  type IForestFitResult,
  FACTORY_IFOREST,
} from "../../engine/iforest-api";

export const IFOREST_PREPROCESS_EXPLORATION_WARNING =
  "Isolation Forest preprocessing fit used the full table (exploration). " +
  "In a predictive pipeline, fit only on training rows (P-27 / F-52).";

export interface IForestPreprocessFit {
  forest: IForestFitResult;
  /** Row indices used for fit. */
  fitRowIndices: number[];
  mode: "predictive" | "exploration";
  explorationWarning?: string;
}

export interface IForestPreprocessOptions {
  nEstimators?: number;
  maxSamples?: "auto" | number;
  contamination?: "auto" | number;
  bootstrap?: boolean;
  seed?: bigint;
  /**
   * Predictive: required train indices. Exploration: omit to fit all rows
   * (sets explorationWarning).
   */
  fitRowIndices?: number[];
  mode?: "predictive" | "exploration";
}

function gatherRows(
  X: number[],
  nFeatures: number,
  rowIndices: number[],
): number[] {
  const out: number[] = [];
  for (const r of rowIndices) {
    const base = r * nFeatures;
    for (let j = 0; j < nFeatures; j++) out.push(X[base + j]!);
  }
  return out;
}

/**
 * Fit Isolation Forest for preprocessing. Reuses model IF — no second algorithm.
 */
export function fitIForestPreprocess(
  exports: EngineExports,
  X: number[],
  nFeatures: number,
  options: IForestPreprocessOptions = {},
): IForestPreprocessFit {
  const n = X.length / nFeatures;
  if (!Number.isInteger(n) || n < 1) throw new Error("X shape");
  const mode = options.mode ?? (options.fitRowIndices ? "predictive" : "exploration");
  let fitRowIndices: number[];
  let explorationWarning: string | undefined;
  if (mode === "predictive") {
    if (!options.fitRowIndices || options.fitRowIndices.length === 0) {
      throw new Error(
        "Isolation Forest preprocessing in predictive mode requires fitRowIndices (P-27 / F-52)",
      );
    }
    fitRowIndices = options.fitRowIndices;
  } else {
    fitRowIndices =
      options.fitRowIndices ??
      Array.from({ length: n }, (_, i) => i);
    if (!options.fitRowIndices || options.fitRowIndices.length === n) {
      explorationWarning = IFOREST_PREPROCESS_EXPLORATION_WARNING;
    }
  }
  for (const i of fitRowIndices) {
    if (!Number.isInteger(i) || i < 0 || i >= n) {
      throw new Error(`Fit row index out of range: ${i}`);
    }
  }
  const Xtrain = gatherRows(X, nFeatures, fitRowIndices);
  const forest = fitIsolationForest(exports, Xtrain, nFeatures, {
    nEstimators: options.nEstimators ?? FACTORY_IFOREST.nEstimators,
    maxSamples: options.maxSamples ?? FACTORY_IFOREST.maxSamples,
    contamination: options.contamination ?? FACTORY_IFOREST.contamination,
    bootstrap: options.bootstrap ?? FACTORY_IFOREST.bootstrap,
    seed: options.seed ?? FACTORY_IFOREST.seed,
  });
  const result: IForestPreprocessFit = { forest, fitRowIndices, mode };
  if (explorationWarning !== undefined) {
    result.explorationWarning = explorationWarning;
  }
  return result;
}

/**
 * Apply fitted IF to a matrix: anomaly scores and ±1 predictions (A-IF-02).
 */
export function transformIForestPreprocess(
  exports: EngineExports,
  X: number[],
  fit: IForestPreprocessFit,
): { scores: number[]; decision: number[]; predictions: number[] } {
  return scoreIsolationForest(exports, X, fit.forest);
}

/**
 * Convenience: fit on train indices, flag outliers on full X (predict=-1).
 */
export function fitDetectIForestOutliers(
  exports: EngineExports,
  X: number[],
  nFeatures: number,
  options: IForestPreprocessOptions = {},
): {
  fit: IForestPreprocessFit;
  scores: number[];
  decision: number[];
  outlierFlags: boolean[];
} {
  const fit = fitIForestPreprocess(exports, X, nFeatures, options);
  const scored = transformIForestPreprocess(exports, X, fit);
  return {
    fit,
    scores: scored.scores,
    decision: scored.decision,
    outlierFlags: scored.predictions.map((p) => p === -1),
  };
}
