/**
 * Immutable experiment snapshots and CV result types (MET-13 / MET-14 / F-47).
 */

export type MetricKind = "regression" | "classification" | "unsupervised";

export type CvKind =
  | "kfold"
  | "stratified_kfold"
  | "group_kfold"
  | "timeseries"
  | "leave_one_out"
  | "leave_p_groups_out";

export interface MetricSettings {
  /** Primary ranking metric (MET-11). */
  primary: string;
  higherBetter: boolean;
}

export interface ExperimentMetrics {
  /** Successful fold or partition scores for the primary metric. */
  primaryValue: number;
  rows: readonly { name: string; value: number }[];
}

/**
 * Frozen snapshot — never mutate after creation (F-34 / experiment immutability).
 */
export interface ExperimentSnapshot {
  readonly id: string;
  /** Monotonic creation order for MET-12 display ties. */
  readonly createdOrder: number;
  readonly createdAtIso: string;
  readonly algorithmId: string;
  readonly featureNames: readonly string[];
  readonly targetName: string;
  readonly seed: string;
  readonly splitKind: string;
  readonly datasetFingerprint: string;
  readonly nTrain: number;
  readonly nEval: number;
  /** Evaluation row ids — must match exactly for MET-13 comparison. */
  readonly evalRowIds: readonly string[];
  readonly metricKind: MetricKind;
  readonly metricSettings: Readonly<MetricSettings>;
  /** Category order / label codes; null for regression. */
  readonly labelMapping: readonly string[] | null;
  /** Positive class label when binary; otherwise null. */
  readonly positiveLabel: string | null;
  readonly metrics: Readonly<ExperimentMetrics>;
  /** Optional CV summary attached to this snapshot. */
  readonly cvSummary: Readonly<CvSummary> | null;
  readonly notes: string;
}

export interface FoldScore {
  repeat: number;
  fold: number;
  /** Primary metric on the fold test partition; omitted when fold failed. */
  value?: number;
  error?: string;
}

/** MET-14: mean + sample std (ddof = folds−1) over successful folds. */
export interface CvSummary {
  kind: CvKind;
  nFolds: number;
  nRepeats: number;
  seed: string;
  shuffle: boolean;
  primary: string;
  foldScores: readonly FoldScore[];
  /** Successful fold values only. */
  successfulValues: readonly number[];
  mean: number | null;
  /** Sample std with divisor n−1; undefined when fewer than 2 successes. */
  sampleStd: number | null;
  failedFolds: readonly { repeat: number; fold: number; error: string }[];
}

export interface CompareDifference {
  field: string;
  left: string;
  right: string;
}

export type CompareResult =
  | {
      ok: true;
      differences: CompareDifference[];
      tie: boolean;
      leftRankNote: string;
    }
  | {
      ok: false;
      reason: string;
    };
