/**
 * Split / CV types from P-31 and F-47. Factory values are fixed here — do not invent.
 */

export const FACTORY_TRAIN_TEST = { train: 0.8, test: 0.2 } as const;
export const FACTORY_TRAIN_VAL_TEST = {
  train: 0.6,
  validation: 0.2,
  test: 0.2,
} as const;
export const FACTORY_SPLIT_SEED = 0n;
export const FACTORY_SPLIT_SHUFFLE = true;
export const FACTORY_STRATIFY = false;
export const FACTORY_CV_FOLDS = 5;
export const FACTORY_CV_REPEATS = 1;
export const FACTORY_CV_SHUFFLE_KFOLD = true;
export const FACTORY_CV_SHUFFLE_GROUP_TIME = false;

export type PartitionName = "train" | "validation" | "test";

export interface SplitPartition {
  name: PartitionName;
  /** Indices into the parent dataset row order. */
  rowIndices: number[];
}

export interface SplitResult {
  kind: "train_test" | "train_val_test" | "temporal" | "group";
  seed: bigint;
  shuffle: boolean;
  stratified: boolean;
  partitions: SplitPartition[];
  /** Row ids preserved from the parent for each partition index. */
  rowIdsByPartition: Record<string, string[]>;
}

export interface FoldSplit {
  repeat: number;
  fold: number;
  trainIndices: number[];
  testIndices: number[];
}

export interface CvResult {
  kind: "kfold" | "stratified_kfold" | "group_kfold" | "timeseries" | "leave_one_out" | "leave_p_groups_out";
  nFolds: number;
  nRepeats: number;
  seed: bigint;
  shuffle: boolean;
  folds: FoldSplit[];
}

export type FitMode = "predictive" | "exploration";
