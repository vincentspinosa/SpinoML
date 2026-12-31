/**
 * What the examples of the preprocessing functions and of the models are given. They read the files of
 * `website/docs/example-files.ts`, and the test `package/tests/docs-run.test.ts` runs them all.
 */

interface OpExample {
  /** What the function is given after the dataset. */
  options: string;
  /** The file it reads: `customers.csv` when absent. */
  file?: string;
  /** The column to predict, for a step that needs it. */
  target?: string;
  /** The file of the other dataset, `otherDataset` in the options. */
  other?: string;
  /** The step made before: its function, and what it is given. */
  before?: [fn: string, options: string];
  /** What is printed: the columns when absent. */
  shows?: string;
}

const ROWS = "newDataset.nRows";
const FIRST_ROWS = "newDataset.rows({ start: 0, stop: 3 })";

export const OP_EXAMPLES: Record<string, OpExample> = {
  drop_columns: { options: '{ columns: ["customer_id", "phone"] }' },
  keep_columns: { options: '{ columns: ["age", "income", "city", "churned"] }' },
  correlation_filter: { options: '{ columns: ["visits", "purchases", "spending"], threshold: 0.8 }' },
  filter_rows: { options: "{ formula: '[age] >= 18 and [city] == \"Paris\"' }", shows: ROWS },
  sample_rows: { options: '{ mode: "fraction", fraction: 0.1, seed: "42" }', shows: ROWS },
  drop_duplicates: { options: '{ columns: ["customer_id"], keep: "last" }', shows: ROWS },
  sort_rows: { options: '{ columns: ["city", "income"], descending: ["income"] }', shows: FIRST_ROWS },
  one_hot: { options: '{ columns: ["city", "plan"], handleUnknown: "ignore" }' },
  encode_ordinal: { options: '{ columns: ["plan"], order: "custom", categories: ["basic", "family", "premium"] }' },
  rare_group: { options: '{ columns: ["city"], minCount: 50, label: "Other" }' },
  recode: { options: '{ columns: ["plan"], mapping: { basic: "standard", family: "standard" } }' },
  target_encode: { options: '{ columns: ["city"], folds: 5 }', target: "churned" },
  scale_minmax: { options: '{ columns: ["age", "income"], low: 0, high: 1 }' },
  scale_standard: { options: '{ columns: ["age", "income"] }' },
  scale_robust: { options: '{ columns: ["income", "spending"], quantileLow: 10, quantileHigh: 90 }' },
  log: { options: '{ columns: ["income"], base: "10" }' },
  yeo_johnson: { options: '{ columns: ["income", "spending"] }' },
  binning: { options: '{ columns: ["age"], strategy: "explicit", edges: [30, 45, 60] }' },
  cast: { options: '{ columns: ["zip_code"], to: "Categorical" }' },
  rename_column: { options: '{ columns: ["income"], newName: "yearly_income" }' },
  add_row_index: { options: '{ name: "row_number", start: 1 }' },
  polynomial_features: { options: '{ columns: ["age", "income"], degree: 2 }' },
  group_stats: { options: '{ columns: ["income"], groupBy: "city", stat: "mean" }' },
  impute_simple: { options: '{ columns: ["income"], strategy: "median", addIndicator: true }' },
  impute_knn: { options: '{ columns: ["income", "visits", "spending"], k: 5 }' },
  impute_group: { options: '{ columns: ["income"], groupBy: "city", strategy: "median" }' },
  missing_indicator: { options: '{ columns: ["phone", "referral"] }' },
  fill_forward: { options: '{ columns: ["sales"], limit: 3 }', file: "sales.csv" },
  interpolate_linear: { options: '{ columns: ["sales", "orders"], orderBy: "day" }', file: "sales.csv" },
  drop_rows_missing: { options: '{ columns: ["phone"], how: "any" }', shows: ROWS },
  outliers: { options: '{ columns: ["income", "spending"], method: "iqr", action: "cap" }' },
  outliers_remove_rows: { options: '{ columns: ["spending"], method: "z", zThreshold: 3 }', shows: ROWS },
  text_match: { options: '{ columns: ["comment"], mode: "contains", value: "refund" }' },
  text_length: { options: '{ columns: ["comment"] }' },
  text_extract: { options: '{ columns: ["email"], pattern: "@(.+)$" }' },
  text_case: { options: '{ columns: ["city"], mode: "upper" }' },
  text_replace: { options: '{ columns: ["plan"], find: "premium", replaceWith: "gold" }' },
  text_concat: { options: '{ columns: ["city", "plan"], separator: " / ", name: "city_and_plan" }' },
  text_count: { options: '{ columns: ["comment"], pattern: "!" }' },
  date_parts: { options: '{ columns: ["signup_date"], parts: ["year", "month", "dayofweek"] }' },
  date_difference: { options: '{ columns: ["last_visit"], other: "signup_date", unit: "days" }' },
  cyclical_encode: { options: '{ columns: ["signup_date_month"], period: 12 }', before: ["dateParts", '{ columns: ["signup_date"], parts: ["month"] }'] },
  lag: { options: '{ columns: ["sales"], periods: 7 }', file: "sales.csv" },
  diff: { options: '{ columns: ["sales"], periods: 1, mode: "pct_change" }', file: "sales.csv" },
  rolling: { options: '{ columns: ["sales"], window: 7, stat: "mean" }', file: "sales.csv" },
  concat_rows: { options: '{ others: [otherDataset], sourceColumn: "file" }', other: "customers_2027.csv", shows: ROWS },
  join: { options: '{ other: otherDataset, how: "left", leftKeys: ["customer_id"], rightKeys: ["customer_id"] }', other: "orders.csv" },
  group_by: { options: '{ keys: ["city"], columns: ["income", "spending"], aggregations: ["mean", "max"] }', shows: FIRST_ROWS },
  smote: { options: '{ columns: ["age", "visits", "purchases"], k: 5 }', target: "churned", shows: ROWS },
  expression: { options: '{ formula: "[income] / 12", name: "monthly_income" }' },
  split_train_test: { options: '{ test: 0.2, stratify: "column", stratifyColumn: "churned", seed: "42" }' },
  split_train_val_test: { options: '{ validation: 0.15, test: 0.15, seed: "42" }' },
  split_temporal: { options: '{ timeColumn: "signup_date", test: 0.2 }' },
  split_group: { options: '{ groupColumn: "city", test: 0.2, seed: "42" }' },
};

/** The parameters of each model in its example. */
export const MODEL_EXAMPLES: Record<string, string> = {
  logistic_regression: '{ penalty: "l2", C: 0.5 }',
  random_forest_classifier: "{ nEstimators: 200, maxDepth: 8 }",
  gradient_boosting_classifier: "{ nEstimators: 200, learningRate: 0.05 }",
  calibrated: '{ baseAlgorithm: "random_forest_classifier", method: "sigmoid" }',
  dummy_classifier: "",
  linear_regression: "{ confidenceLevel: 0.9 }",
  ridge: '{ alphaSelection: "loo", alphas: [0.1, 1, 10] }',
  lasso: '{ alphaSelection: "cv", cvFolds: 5 }',
  random_forest_regressor: "{ nEstimators: 200, maxDepth: 8 }",
  gradient_boosting_regressor: "{ nEstimators: 200, learningRate: 0.05 }",
  mlp: "{ hiddenLayers: [32, 16], epochs: 200 }",
  dummy_regressor: '{ strategy: "median" }',
  kmeans: "{ nClusters: 3 }",
  isolation_forest: "{ nEstimators: 200, contamination: 0.05 }",
};
