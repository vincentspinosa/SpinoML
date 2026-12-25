/**
 * UI ↔ engine availability (Vincent lock):
 * If an algorithm or engine edge is not built, do not present it as accessible.
 * Prefer hide over a dead control; if shown disabled, say why briefly.
 * No fake backends. No invented About Us / emails / download / GitHub URLs.
 */

import { PROVEN_LINEAR_ALGORITHMS } from "../export/foreign/catalog";
import { TRAIN_CATALOG } from "../training/catalog";

/** Preprocess op ids that mutate data or run a real path — selectable in the UI. */
export const PREPROCESS_UI_OPS = [
  "standard",
  "minmax01",
  "minmax11",
  "mean",
  "median",
  "mode",
  "constant",
  "onehot",
  "onehot_ignore",
  "onehot_drop",
  "label_target",
  "label_id",
  "boxcox",
  "yeo",
  "quantile",
  "bin",
  "poly",
  "lag",
  "roll",
  "ffill",
  "bfill",
  "interp",
  "z_cap",
  "modz_cap",
  "iqr_remove",
  "pct_flag",
  "var",
  "corr",
  "drop_miss_col",
  "sort_asc",
  "drop_duplicates",
  "drop_empty_rows",
  "drop_empty_cols",
  "sample_rows",
  "concat",
  // join_note intentionally omitted — API exists but UI Apply was log-only
  "length",
  "missing_flag",
  "trim",
  "lower",
  "upper",
  "split_part",
  "expr_col",
  "train_test",
] as const;

export type PreprocessUiOp = (typeof PREPROCESS_UI_OPS)[number];

/** Ops that must never appear as selectable Apply targets. */
export const PREPROCESS_HIDDEN_OPS = ["join_note"] as const;

export function isPreprocessOpSelectable(opId: string): boolean {
  return (PREPROCESS_UI_OPS as readonly string[]).includes(opId);
}

/** Clustering algos that use n_clusters / n_components in Train UI. */
export function showsNClustersControl(algorithmId: string): boolean {
  if (algorithmId === "dbscan") return false; // eps/min_samples only; n_clusters ignored
  const entry = TRAIN_CATALOG.find((c) => c.algorithmId === algorithmId);
  return entry?.taskFamily === "clustering";
}

/** Algorithms with proven foreign checkpoint formats (parity-tested). */
export function hasProvenForeignCheckpoint(algorithmId: string): boolean {
  return (PROVEN_LINEAR_ALGORITHMS as readonly string[]).includes(algorithmId);
}

/**
 * Hyperparameter search distributions selectable for a strategy.
 * Grid accepts explicit lists only — continuous ranges stay hidden (deferred).
 */
export function searchableDistsForStrategy(
  strategy: "grid" | "random",
): Array<"list" | "uniform" | "log_uniform"> {
  if (strategy === "grid") return ["list"];
  return ["list", "uniform", "log_uniform"];
}

/** MLP BN flags that stay deferred — never offer in Train UI. */
export const MLP_DEFERRED_UI_FLAGS = [
  "batchNormAffineFalse",
  "batchNormTrackRunningStatsFalse",
] as const;

/**
 * SVC Platt probability control: only when kernel SMO path is used.
 * Linear LIBLINEAR path does not expose probability=True in Train UI.
 */
export function showsSvcProbabilityControl(
  algorithmId: string,
  kernel: string,
): boolean {
  return algorithmId === "svc" && kernel !== "linear";
}
