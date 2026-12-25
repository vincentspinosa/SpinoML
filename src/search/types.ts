/**
 * F-48 hyperparameter search types (register-locked strategies only).
 */

import type { AdapterOptions } from "../training/adapters";
import type { CvSummary } from "../experiments/types";
import type { FitPredictBundle } from "../training/adapters";

/**
 * Parameters proven through AdapterOptions (legacy F-48 search behind the Experiments page).
 * Superseded by search v2 (experiment-search.ts), whose spaces come from the algorithm schemas;
 * this list goes when the UI plan moves the page to v2.
 */
export type SearchableParam =
  | "alpha"
  | "l1Ratio"
  | "C"
  | "learningRate"
  | "epochs"
  | "batchSize"
  | "nClusters"
  | "nComponents"
  | "fitIntercept";

/**
 * Explicit list, or continuous uniform / log-uniform (randomized search only).
 * Grid search accepts list only — continuous ranges are deferred for grid
 * (discretization not locked in the register).
 */
export type ParamDistribution =
  | { kind: "list"; values: Array<number | boolean> }
  | { kind: "uniform"; low: number; high: number }
  | { kind: "log_uniform"; low: number; high: number };

export type SearchSpace = Partial<Record<SearchableParam, ParamDistribution>>;

export type SearchStrategy = "grid" | "random";

export interface SearchConfig {
  strategy: SearchStrategy;
  space: SearchSpace;
  /** Randomized search only; factory 10 (F-48). */
  nIter?: number;
  /** Shared with CV / model seed; search draws use STREAM_SEARCH. */
  seed: bigint;
  algorithmId: string;
  featureRefs: string[];
  targetRef: string;
  /** Base options merged under each trial (non-searched keys). */
  baseOptions?: AdapterOptions;
  /** CV fold count (F-47 factory 5 when omitted). */
  nFolds?: number;
  nRepeats?: number;
  cvKind?: "kfold" | "stratified_kfold";
  stratifyColumn?: string;
}

export interface SearchTrial {
  /** Deterministic enumeration index (0-based). */
  index: number;
  params: AdapterOptions;
  /** Mean CV primary score when successful. */
  score: number | null;
  higherBetter: boolean;
  primary: string;
  cvSummary: CvSummary | null;
  error: string | null;
  /** True when this trial shares the winning score. */
  tiedBest: boolean;
}

export interface SearchResult {
  strategy: SearchStrategy;
  trials: SearchTrial[];
  /** First tied best in enumeration order; null if every trial failed. */
  bestIndex: number | null;
  bestParams: AdapterOptions | null;
  /** All trial indices that share the best score. */
  tiedBestIndices: number[];
  tieAnnounced: boolean;
  /** Refit bundle on the full training partition (null if no successful trial). */
  refit: FitPredictBundle | null;
  nTrain: number;
}
