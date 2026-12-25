/**
 * Action palette categories (MVP plan 4.3), keyed by operation id. Every registered operation
 * belongs to exactly one category (unit test). A category with one action adds it directly; one
 * with several opens its list. "Normalization" = min–max to [0, 1] and row normalization;
 * "Scaling" = standard, robust, max-abs and the others (the docs say so: the words are used
 * loosely in the field). Splits are not in the palette: the download section places them (part 2).
 */
export interface Category {
  id: string;
  labelKey: string;
  ops: readonly string[];
  /** Shown in the palette (false: placed by another control). */
  palette: boolean;
}

export const CATEGORIES: readonly Category[] = [
  { id: "delete_id", labelKey: "sb.cat.deleteId", palette: true, ops: ["drop_column_by_index"] },
  { id: "feature_selection", labelKey: "sb.cat.featureSelection", palette: true, ops: ["drop_columns", "keep_columns", "variance_threshold", "correlation_filter", "select_univariate", "rfe", "rfecv", "sequential_select", "select_from_model"] },
  { id: "row_selection", labelKey: "sb.cat.rowSelection", palette: true, ops: ["filter_rows", "sample_rows", "drop_duplicates", "sort_rows", "keep_rows_position", "top_n_rows", "flag_duplicates", "explode_rows"] },
  { id: "one_hot", labelKey: "sb.cat.oneHot", palette: true, ops: ["one_hot"] },
  { id: "other_encodings", labelKey: "sb.cat.otherEncodings", palette: true, ops: ["encode_ordinal", "frequency_encode", "rare_group", "recode", "target_encode", "multi_label_one_hot"] },
  { id: "normalization", labelKey: "sb.cat.normalization", palette: true, ops: ["scale_minmax", "normalize_rows"] },
  { id: "scaling", labelKey: "sb.cat.scaling", palette: true, ops: ["scale_standard", "scale_robust", "scale_maxabs", "scale_decimal", "scale_pareto"] },
  {
    id: "transform",
    labelKey: "sb.cat.transform",
    palette: true,
    ops: ["math_ops", "log", "power", "box_cox", "yeo_johnson", "quantile_transform", "rank", "binning", "binarize", "clip", "round", "cast", "rename_column", "add_row_index", "polynomial_features", "row_aggregate", "vector_operation", "pca_features", "group_stats", "replace_values", "reorder_columns", "row_number_in_group"],
  },
  { id: "missing", labelKey: "sb.cat.missing", palette: true, ops: ["impute_simple", "impute_knn", "impute_iterative", "impute_group", "missing_indicator", "fill_forward", "fill_backward", "interpolate_linear", "drop_rows_missing"] },
  { id: "outliers", labelKey: "sb.cat.outliers", palette: true, ops: ["outliers", "outliers_remove_rows", "outliers_multivariate", "outliers_multivariate_remove"] },
  { id: "text", labelKey: "sb.cat.text", palette: true, ops: ["text_match", "text_length", "text_split_part", "text_extract", "text_case", "text_replace", "text_concat", "text_pad", "text_slice", "text_count", "text_split_columns", "text_normalize"] },
  { id: "dates", labelKey: "sb.cat.dates", palette: true, ops: ["date_parts", "date_difference", "cyclical_encode", "lag", "diff", "rolling", "cumulative", "ewm_mean", "date_truncate", "date_shift", "date_to_text"] },
  { id: "combine", labelKey: "sb.cat.combine", palette: true, ops: ["concat_rows", "join", "concat_columns", "row_set_operation", "join_asof", "fill_from_other"] },
  { id: "reshape", labelKey: "sb.cat.reshape", palette: true, ops: ["group_by", "pivot_wider", "melt_longer", "transpose"] },
  { id: "imbalance", labelKey: "sb.cat.imbalance", palette: true, ops: ["undersample", "oversample", "smote"] },
  { id: "formula", labelKey: "sb.cat.formula", palette: true, ops: ["expression"] },
  { id: "split", labelKey: "sb.cat.split", palette: false, ops: ["split_train_test", "split_train_val_test", "split_temporal", "split_group"] },
];

export function categoryOf(opId: string): Category | undefined {
  return CATEGORIES.find((c) => c.ops.includes(opId));
}
