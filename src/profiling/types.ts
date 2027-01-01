/**
 * profiling summaries and correlation chart records.
 */

export interface NumericProfile {
  columnName: string;
  count: number;
  missingCount: number;
  /** Undefined when count < 1. */
  mean: number | null;
  /** Sample std (ddof=1); undefined when count < 2. */
  sampleStd: number | null;
  min: number | null;
  /** Type-7 quartiles. */
  q1: number | null;
  q2: number | null;
  q3: number | null;
  max: number | null;
  /** Adjusted Fisher-Pearson sample skewness (pandas .skew()); null when count < 3 or std=0. */
  skewness: number | null;
  /** Bias-corrected excess kurtosis (pandas .kurt()); null when count < 4 or std=0. */
  kurtosis: number | null;
  /** Distinct finite values. */
  uniqueCount: number;
  /** Most frequent finite value (smallest on ties, as pandas .mode()[0]). A text when it is a whole number too long for a number. */
  mode: number | string | null;
  modeCount: number;
  /** Coefficient of variation: sample std / mean (null when mean = 0). */
  cv: number | null;
  zeroCount: number;
  zeroFraction: number | null;
}

export interface CategoricalLevel {
  category: string;
  count: number;
  proportion: number;
}

export interface CategoricalProfile {
  columnName: string;
  count: number;
  missingCount: number;
  levels: CategoricalLevel[];
  uniqueCount: number;
  /** Most frequent level (first in level order on ties). */
  mode: string | null;
  modeCount: number;
}

export type CorrMethod = "pearson" | "spearman" | "kendall";

export interface CorrelationCell {
  i: number;
  j: number;
  /** Null when undefined (constant column or <2 pairwise points). */
  value: number | null;
  pairwiseCount: number;
  undefinedReason: string | null;
  /** Two-sided p-value of the coefficient (scipy pearsonr / spearmanr / kendalltau). */
  pValue: number | null;
}

export interface CorrelationMatrix {
  method: CorrMethod;
  columnNames: string[];
  cells: CorrelationCell[];
}
