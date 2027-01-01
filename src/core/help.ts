/** What each option and each metric means, in one simple sentence: for the completion in an editor, the forms and the Documentation. An option whose specification has its own `doc` isn't here. */
import type { ParamSpec } from "./params";

const OUTLIER = {
  method: "How a value is judged too far: iqr (outside the box of a box plot), z (far from the mean), mod_z (far from the median) or percentile.",
  zThreshold: "Values further than this many standard deviations from the mean are outliers.",
  modZThreshold: "Values whose distance to the median, in robust units, is above this are outliers.",
  iqrMultiplier: "Values further than this many times the interquartile range from the box are outliers.",
  percentileLow: "Values under this percentile are outliers (0.01: the lowest 1 %).",
  percentileHigh: "Values above this percentile are outliers (0.99: the highest 1 %).",
};
const SEED = "The same seed gives the same result again.";
const FOREST = {
  nEstimators: "Number of trees. More is steadier, and slower.",
  minSamplesSplit: "A group with fewer rows isn't split any more.",
  minSamplesLeaf: "Each final group keeps at least this many rows. A larger value gives a simpler model.",
  minImpurityDecrease: "A split is made only when it improves the tree by at least this much.",
  splitter: "best: the best cut of each column. random: a cut drawn at random, which is faster.",
  bootstrap: "Each tree learns from its own random draw of the rows.",
};

/** By operation or model, then by option. */
const OPTIONS: Record<string, Record<string, string>> = {
  rename_column: { newName: "The new name of the column." },
  cast: { to: "The new type. Values that can't be converted become missing." },
  drop_duplicates: { keep: "Which of the equal rows stays: the first, the last, or none of them." },
  sample_rows: { mode: "Give a share of the rows (fraction) or a number of rows (count).", fraction: "Share of the rows to keep (0.1: 10 %).", count: "Number of rows to keep.", replace: "The same row can be drawn several times.", seed: SEED },
  add_row_index: { name: "The name of the new column.", start: "The number of the first row." },
  expression: { formula: "The formula, with the columns between brackets: [price] * [quantity].", name: "The name of the new column." },
  filter_rows: { formula: "The rows for which this formula is true stay: [age] >= 18 and [city] == \"Paris\"." },
  concat_rows: { others: "The datasets whose rows are added below.", columns: "union: every column, missing where a dataset doesn't have it. intersection: only the columns they all have." },
  join: { other: "The dataset to join.", how: "The rows that stay. left: all those of this dataset. inner: only those found in both. right: all those of the other one. full: all the rows of both. semi: this dataset's rows that have a match, without new columns. anti: those that have none. cross: every pair of rows.", validate: "Refuse the join when a key appears several times where it shouldn't: many_to_one checks that each key is unique in the other dataset." },
  group_stats: { groupBy: "The column that makes the groups.", stat: "What is computed for each group. The new column gives every row the value of its group." },
  impute_simple: { strategy: "What fills the gaps: the mean, the median, the most frequent value, or a constant that you choose." },
  interpolate_linear: { method: "linear: on the line between the two neighbours. nearest: the closest neighbour. pad: the previous value." },
  drop_rows_missing: { how: "any: one missing value is enough to drop the row. all: only the rows where everything is missing. threshold: the rows with too few values." },
  impute_knn: { k: "Number of similar rows whose values are averaged.", weights: "uniform: each of these rows counts the same. distance: the closest ones count more." },
  impute_group: { groupBy: "The column that makes the groups.", strategy: "What fills the gaps of a group: its mean, its median or its most frequent value." },
  outliers: { ...OUTLIER, action: "What an outlier becomes: cap (the nearest accepted value), set_missing, replace_median, or flag (a new column says which rows are outliers)." },
  outliers_remove_rows: OUTLIER,
  scale_minmax: { low: "The smallest value of the training rows becomes this.", high: "The largest value of the training rows becomes this." },
  scale_robust: { withCentering: "Subtract the median.", withScaling: "Divide by the distance between the two quantiles.", quantileLow: "The lower quantile, in percent.", quantileHigh: "The upper quantile, in percent." },
  log: { base: "The logarithm: e (natural), 2, 10, or log1p, which is log(1 + x) and accepts 0." },
  binning: { strategy: "How the bins are cut: uniform (same width), quantile (same number of rows) or explicit (the edges that you give).", nBins: "Number of bins.", output: "ordinal: one column with the bin's number. onehot: one 0/1 column per bin." },
  encode_ordinal: { order: "The order of the categories: lexical (alphabetical), appearance (as first seen) or custom (yours, in categories).", handleUnknown: "A category never seen in training: error, or missing." },
  rare_group: { minCount: "Categories seen fewer times than this in the training rows are grouped.", label: "The name of the group." },
  target_encode: { folds: "Number of parts used to encode the training rows: each part is encoded with the others.", seed: SEED },
  text_match: { mode: "What is looked for: contains, equals, in_list, prefix, suffix or regex.", value: "The text to look for (every mode but in_list).", values: "The texts to look for (mode in_list).", caseSensitive: "Paris and paris are different." },
  text_extract: { pattern: "A regular expression. The part between parentheses is kept: (\\d+) takes the first number." },
  text_case: { mode: "trim, lstrip and rstrip remove the spaces around the text, before it or after it; lower, upper, title, capitalize and swapcase change the letters." },
  text_replace: { find: "The text to replace.", replaceWith: "What replaces it (empty: it is removed).", regex: "find is a regular expression." },
  text_concat: { separator: "What is written between two texts.", name: "The name of the new column.", skipMissing: "Leave the missing texts out. Without it, one missing text makes the whole result missing." },
  text_count: { pattern: "The text to count.", regex: "pattern is a regular expression." },
  date_parts: { parts: "The parts to extract, each in its own column.", dropOriginal: "Remove the date column." },
  date_difference: { other: "The date that is subtracted.", unit: "The unit of the result." },
  cyclical_encode: { dropOriginal: "Remove the original column." },
  diff: { periods: "Compare with the row that is this many rows before (negative: after). The first rows of each group have none, so their value is missing.", mode: "diff: the difference. pct_change: the relative change (0.1: + 10 %)." },
  rolling: { window: "Number of rows in the window, the current one included.", stat: "What is computed on the window.", closed: "right: the window ends with the current row. left: it ends with the row before, so a value never uses itself." },
  polynomial_features: { degree: "The highest power: 2 adds the squares and the products of two columns, 3 the cubes too.", interactionOnly: "Only products of different columns, without squares." },
  correlation_filter: { threshold: "When two columns are more correlated than this, one of them is removed." },
  smote: { k: "A new row is made between a real one and one of its this many nearest neighbours.", seed: SEED },
  split_train_test: { test: "Share of the rows in the test part (0.2: 20 %).", stratifyColumn: "Keep the same shares of this column's categories in every part.", shuffle: "Shuffle the rows first. false keeps their order.", seed: SEED },
  split_train_val_test: { validation: "Share of the rows in the validation part.", test: "Share of the rows in the test part.", stratifyColumn: "Keep the same shares of this column's categories in every part.", shuffle: "Shuffle the rows first. false keeps their order.", seed: SEED },
  split_temporal: { validation: "Share of the rows in the validation part, just before the test part (0: none).", test: "Share of the rows in the test part: the most recent ones." },
  split_group: { test: "Share of the groups in the test part.", shuffle: "Draw the groups at random. false keeps their order.", seed: SEED },
  linear_regression: { confidenceLevel: "Level of the confidence intervals of the coefficients (0.95: 95 %)." },
  ridge: { alphas: "The strengths to try when alpha is chosen by cross-validation." },
  lasso: { nAlphas: "Number of strengths tried when alpha is chosen by cross-validation.", cvFolds: "Number of parts of that cross-validation.", tol: "The training stops when the coefficients change less than this.", maxIter: "Largest number of passes over the columns.", selection: "cyclic: the columns one after the other. random: a random column each time, sometimes faster." },
  logistic_regression: { penalty: "How large coefficients are held back: l2 (reduced), l1 (some become 0), elasticnet (both) or none.", l1Ratio: "Share of l1 in elasticnet (0: only l2, 1: only l1).", tol: "The training stops when it improves by less than this.", maxIter: "Largest number of iterations.", confidenceLevel: "Level of the confidence intervals of the coefficients (0.95: 95 %)." },
  random_forest_regressor: { ...FOREST, criterion: "What a split improves: squared_error (the mean of each group), absolute_error (its median) or poisson (counts)." },
  random_forest_classifier: { ...FOREST, criterion: "What a split improves: gini or entropy. The results are close." },
  gradient_boosting_regressor: { ...FOREST, loss: "The errors that are reduced: squared_error, absolute_error (less sensitive to outliers), huber (between the two) or quantile (to predict a quantile).", maxDepth: "Largest number of successive splits in a tree." },
  gradient_boosting_classifier: { ...FOREST, maxDepth: "Largest number of successive splits in a tree." },
  mlp: {
    leakySlope: "Slope of leaky_relu for the negative values.", eluAlpha: "The value that elu tends to for very negative inputs, with a minus sign.", epochs: "Number of passes over the training rows.", batchSize: "Number of rows between two corrections of the weights.", learningRate: "Size of each correction of the weights. Too large, the loss jumps; too small, it hardly moves. 0.001 suits adam; sgd often needs 0.01 to 0.1, and adadelta 1.",
    beta1: "Share of the previous corrections kept in the next one.", nadamMomentumDecay: "Speed at which nadam reduces its momentum.", lbfgsHistorySize: "Number of past steps that L-BFGS remembers.", eps: "A tiny number that avoids a division by 0.", momentum: "Share of the previous correction added to the next one (0: none; 0.9 is usual with sgd).", dampening: "Share of the new gradient left out of the momentum.", nesterov: "Look one step ahead with the momentum. It needs momentum above 0.", rmsCentered: "Also subtract the mean of the gradients.", lrDecay: "How fast adagrad reduces the learning rate.",
    shuffle: "Shuffle the rows at each epoch.", quantile: "The quantile to predict (0.5: the median, 0.9: a value rarely exceeded).", focalGamma: "How much the easy rows count less (0: they all count the same).", huberDelta: "Errors under this are squared, larger ones count less.", dropout: "Share of the neurons switched off at random during the training, against overfitting (0.2: 20 %).", l1Penalty: "Penalty on the size of the weights: some become 0.", l2Penalty: "Penalty on the square of the weights: they stay small.", gradClip: "Limit the size of the corrections, against jumps of the loss.", gradClipMaxNorm: "The largest size allowed.",
    batchNorm: "Bring the values of each layer to the same scale, batch by batch.", bnMomentum: "Share of the new batch in the running mean of batchNorm.", bnEps: "A tiny number that avoids a division by 0 in batchNorm.", lrSchedule: "How the learning rate changes during the training (none: it doesn't).", scheduleExpGamma: "At each epoch, the learning rate is multiplied by this.", schedulePlateauPatience: "Number of epochs without progress before the learning rate is reduced.", scheduleCosineEtaMin: "The smallest learning rate of the cosine.", oneCyclePctStart: "Share of the training during which the learning rate goes up.", oneCycleDivFactor: "The learning rate starts at its highest value divided by this.", oneCycleFinalDivFactor: "It ends at its first value divided by this.",
    warmupStartFactor: "During the warm-up, the learning rate starts at this share of its value.", earlyStopping: "Stop when the loss of the rows kept aside stops improving, and keep the best weights.", patience: "Number of epochs without progress before stopping.", minImprovement: "A smaller improvement doesn't count as progress.",
  },
  kmeans: { nClusters: "Number of groups. A search compares several numbers by their silhouette, and the elbow chart shows them.", init: "k-means++ starts with centres far from each other; random starts with random rows.", maxIter: "Largest number of iterations.", tol: "The search stops when the centres move less than this." },
  isolation_forest: { nEstimators: FOREST.nEstimators, bootstrap: FOREST.bootstrap },
  dummy_regressor: { strategy: "The constant that is always predicted: the mean or the median of the training rows." },
};

/** The names of the columns that an operation makes, when no option gives them. */
const NEW_COLUMNS: Record<string, string> = {
  one_hot: "city_Paris, city_Lyon…",
  text_match: "name_match", text_length: "name_length", text_extract: "name_extract", text_count: "name_count",
  date_parts: "day_year, day_month…", date_difference: "end_minus_start_days", cyclical_encode: "month_sin and month_cos",
  missing_indicator: "age_missing", outliers: 'price_outlier (with action: "flag")',
  group_by: "price_mean, price_sum… (and the key columns)", group_stats: "price_mean_by_city", lag: "price_lag1", diff: "price_diff1", rolling: "price_roll3_mean",
};

/** The options of the charts. */
export const CHART_OPTIONS: Record<string, string> = {
  binCount: "The number of bars. null: chosen from the data (Freedman–Diaconis rule).",
  topN: "How many categories are drawn, the most frequent first. The others are summed in one bar.",
  gridSize: "How many hexagons across the chart: more of them show finer details.",
  method: "pearson: a straight-line relation; spearman and kendall: any relation that always rises or always falls.",
  xColumn: "The column of the horizontal axis: numbers or dates. An empty text: the order of the rows.",
  colorBy: "The column that gives the points their colour.",
  sizeBy: "The numeric column that gives the points their size.",
  "scatter_trend.trend": "A line through the points: ols is straight, lowess follows the curve of the data.",
  lowessFrac: "The share of the points that each place of the lowess curve looks at: a larger one is smoother.",
  seed: "The same seed draws the same rows again.",
  mode: "grouped: side by side; stacked: one above the other; percent: each bar is 100 %.",
  "residuals_vs_fitted.trend": "Draw the lowess curve of the residuals: it should stay near 0.",
  includeIntercept: "Draw the intercept too.",
  source: "permutation: how much the score drops when a column is shuffled; model: the model's own importances; coefficients: their absolute values; auto: the first one that exists.",
  top: "How many features are drawn, the most important first.",
  normalize: "none: numbers of rows; true: shares of each true class; pred: shares of each predicted class; all: shares of all the rows.",
  "reliability.bins": "How many groups of probabilities.",
  strategy: "uniform: groups of the same width; quantile: groups with the same number of rows.",
  "anomaly_scores.bins": "The number of bars.",
  sizes: "Shares of the training rows, separated by commas: 0.1, 0.5, 1.",
  metric: "The metric drawn, such as roc_auc. An empty text: the main one of the task.",
  gridResolution: "How many values of the column are tried.",
  lowerPercentile: "The first value tried, as a percentile of the column (0.05: 5 % of the rows are below).",
  upperPercentile: "The last value tried, as a percentile of the column.",
  iceLines: "How many rows are drawn one by one, behind the average.",
  centered: "Start every line at 0, to compare their shapes.",
  maxRows: "The most rows used: a sample is drawn beyond.",
  kMax: "The largest number of clusters tried.",
};

/** What an operation does, with the names of the columns it makes. */
export const summaryWithNames = (id: string, summary: string): string => (NEW_COLUMNS[id] ? `${summary} New columns: ${NEW_COLUMNS[id]}. To rename one: rename_column.` : summary);

/** The options with a sentence each: their own, or the one above. */
export function withHelp(id: string, params: readonly ParamSpec[]): ParamSpec[] {
  return params.map((p) => (p.doc ? p : { ...p, ...(OPTIONS[id]?.[p.name] ? { doc: OPTIONS[id][p.name] } : {}) }));
}

/** How to read a metric, in simple words. */
export const METRIC_MEANING: Record<string, string> = {
  mae: "The average error, in the unit of the target.",
  mse: "The average of the squared errors: large errors count much more.",
  rmse: "Like the average error, in the unit of the target, but large errors count more.",
  r2: "The share of the variation that the model explains: 1 is perfect, 0 is no better than always predicting the mean.",
  median_absolute_error: "Half of the errors are smaller than this.",
  max_error: "The largest error.",
  mape: "The average error, in percent of the true value. Careful when some true values are close to 0.",
  accuracy: "The share of right answers. Compare it with the share of the largest class.",
  balanced_accuracy: "The average share of right answers of each class, so that a rare class counts as much as a common one.",
  precision: "Of the rows predicted as the class, the share that really are.",
  precision_macro: "The precision, averaged over the classes.",
  precision_weighted: "The precision, averaged over the classes by their number of rows.",
  recall: "Of the rows that really are of the class, the share that the model finds.",
  recall_macro: "The recall, averaged over the classes.",
  recall_weighted: "The recall, averaged over the classes by their number of rows.",
  f1: "One number for precision and recall: high only when both are.",
  f1_macro: "The F1, averaged over the classes.",
  f1_weighted: "The F1, averaged over the classes by their number of rows.",
  mcc: "The agreement between the predictions and the truth: 1 is perfect, 0 is chance. Reliable with rare classes.",
  log_loss: "How far the predicted probabilities are from the truth. Being sure and wrong costs a lot.",
  brier: "The average squared difference between the probability and what happened: 0 is perfect.",
  roc_auc: "The chance that a row of the class gets a higher score than another row: 1 is perfect, 0.5 is chance.",
  average_precision: "The precision, averaged over every threshold. Compare it with the share of the class.",
  roc_auc_ovr: "The ROC AUC of each class against the others, averaged.",
  ece: "The average gap between the predicted probability and the share of right answers: at 0, \"80 %\" is right 8 times out of 10.",
  silhouette: "Are the groups well separated? Above 0.5 they are clear, under 0.25 they hardly exist, and under 0 many rows are in the wrong group.",
  davies_bouldin: "How much the groups overlap: the closer to 0, the better separated. Use it to compare several numbers of groups on the same data.",
  ari: "The agreement of the groups with the known classes: 1 is the same groups, 0 is chance.",
  anomaly_roc_auc: "The chance that a known outlier gets a higher score than an ordinary row: 1 is perfect, 0.5 is chance.",
  outlier_share: "A proportion, not a score: the share of the rows flagged as outliers. The option contamination changes it.",
};
