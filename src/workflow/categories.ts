/**
 * The categories of the preprocessing operations: every registered operation belongs to exactly one
 * (tests/unit/operation-categories.test.ts). "Normalization" puts values between two bounds (min–max);
 * "Scaling" centres them and divides them by their spread (standard, robust).
 */
export interface Category {
  id: string;
  labelKey: string;
  ops: readonly string[];
}

export const CATEGORIES: readonly Category[] = [
  { id: "feature_selection", labelKey: "category.featureSelection", ops: ["drop_columns", "keep_columns", "correlation_filter"] },
  { id: "row_selection", labelKey: "category.rowSelection", ops: ["filter_rows", "sample_rows", "drop_duplicates", "sort_rows"] },
  { id: "one_hot", labelKey: "category.oneHot", ops: ["one_hot"] },
  { id: "other_encodings", labelKey: "category.otherEncodings", ops: ["encode_ordinal", "rare_group", "recode", "target_encode"] },
  { id: "normalization", labelKey: "category.normalization", ops: ["scale_minmax"] },
  { id: "scaling", labelKey: "category.scaling", ops: ["scale_standard", "scale_robust"] },
  {
    id: "transform",
    labelKey: "category.transform",
    ops: ["log", "yeo_johnson", "binning", "cast", "rename_column", "add_row_index", "polynomial_features", "group_stats"],
  },
  { id: "missing", labelKey: "category.missing", ops: ["impute_simple", "impute_knn", "impute_group", "missing_indicator", "fill_forward", "interpolate_linear", "drop_rows_missing"] },
  { id: "outliers", labelKey: "category.outliers", ops: ["outliers", "outliers_remove_rows"] },
  { id: "text", labelKey: "category.text", ops: ["text_match", "text_length", "text_extract", "text_case", "text_replace", "text_concat", "text_count"] },
  { id: "dates", labelKey: "category.dates", ops: ["date_parts", "date_difference", "cyclical_encode", "lag", "diff", "rolling"] },
  { id: "combine", labelKey: "category.combine", ops: ["concat_rows", "join"] },
  { id: "reshape", labelKey: "category.reshape", ops: ["group_by"] },
  { id: "imbalance", labelKey: "category.imbalance", ops: ["smote"] },
  { id: "formula", labelKey: "category.formula", ops: ["expression"] },
  { id: "split", labelKey: "category.split", ops: ["split_train_test", "split_train_val_test", "split_temporal", "split_group"] },
];

export function categoryOf(opId: string): Category | undefined {
  return CATEGORIES.find((c) => c.ops.includes(opId));
}
