# Traceability matrix

Generated 2026-12-31T01:30:19.631Z (SpinoML 1.0.0) by `npm run accuracy`. Do not edit: see "Proving scientific accuracy" in README.md.

Status counts: verified 279.

## preprocessing (112)

| Component | Item | Reference | Status | Cases | Edge | Fuzz | Worst error / tolerance |
|---|---|---|---|---|---|---|---|
| combine | Stack datasets (rows) (`concat_rows`) | pandas.concat([...], join="outer" \| "inner") | verified | 12 | 1 | 1 | 0.0e+0 |
| combine | Join with another dataset (`join`) | pandas.merge(how, left_on, right_on, validate, indicator) — semi/anti as isin filters | verified | 18 | 6 | 1 | 0.0e+0 |
| dates | Cyclical encoding (`cyclical_encode`) | — | verified | 14 | 3 | 1 | 1.1e-4 |
| dates | Date difference (`date_difference`) | (df[a] - df[b]).dt.total_seconds() / unit | verified | 14 | 1 | 1 | 0.0e+0 |
| dates | Date parts (`date_parts`) | pandas Series.dt accessors | verified | 15 | 4 | 1 | 0.0e+0 |
| dates | Difference / % change (`diff`) | pandas.Series.diff / pct_change(fill_method=None) | verified | 22 | 6 | 1 | 2.2e-4 |
| dates | Lag / lead (`lag`) | pandas.Series.shift(k) | verified | 19 | 3 | 1 | 0.0e+0 |
| dates | Rolling window (`rolling`) | pandas.Series.rolling(window, min_periods, closed="right"\|"left") | verified | 64 | 8 | 1 | 6.1e-3 |
| feature_selection | Drop highly correlated features (`correlation_filter`) | — | verified | 18 | 6 | 1 | 0.0e+0 |
| feature_selection | Drop columns (`drop_columns`) | — | verified | 14 | 1 | 1 | 0.0e+0 |
| feature_selection | Keep columns (`keep_columns`) | — | verified | 13 | 2 | 1 | 0.0e+0 |
| formula | New column from a formula (`expression`) | — | verified | 15 | 5 | 1 | 2.6e-4 |
| formula | Formula function abs (`formula.abs`) | numpy | verified | 12 | 1 | 1 | 0.0e+0 |
| formula | Formula function acos (`formula.acos`) | numpy | verified | 12 | 1 | 1 | 2.1e-4 |
| formula | Formula function acosh (`formula.acosh`) | numpy | verified | 12 | 1 | 1 | 2.2e-4 |
| formula | Formula function asin (`formula.asin`) | numpy | verified | 12 | 1 | 1 | 2.1e-4 |
| formula | Formula function asinh (`formula.asinh`) | numpy | verified | 12 | 1 | 1 | 2.2e-4 |
| formula | Formula function atan (`formula.atan`) | numpy | verified | 12 | 1 | 1 | 2.0e-4 |
| formula | Formula function atan2 (`formula.atan2`) | numpy | verified | 12 | 1 | 1 | 2.2e-4 |
| formula | Formula function atanh (`formula.atanh`) | numpy | verified | 12 | 1 | 1 | 1.7e-4 |
| formula | Formula function cbrt (`formula.cbrt`) | numpy | verified | 12 | 1 | 1 | 2.1e-4 |
| formula | Formula function ceil (`formula.ceil`) | numpy | verified | 12 | 1 | 1 | 0.0e+0 |
| formula | Formula function clip (`formula.clip`) | numpy | verified | 12 | 1 | 1 | 0.0e+0 |
| formula | Formula function cos (`formula.cos`) | numpy | verified | 12 | 1 | 1 | 1.1e-4 |
| formula | Formula function cosh (`formula.cosh`) | numpy | verified | 12 | 1 | 1 | 2.2e-4 |
| formula | Formula function erf (`formula.erf`) | numpy | verified | 12 | 1 | 1 | 3.3e-3 |
| formula | Formula function exp (`formula.exp`) | numpy | verified | 12 | 1 | 1 | 2.0e-4 |
| formula | Formula function factorial (`formula.factorial`) | numpy | verified | 12 | 1 | 1 | 9.6e-4 |
| formula | Formula function floor (`formula.floor`) | numpy | verified | 12 | 1 | 1 | 0.0e+0 |
| formula | Formula function gamma (`formula.gamma`) | numpy | verified | 12 | 1 | 1 | 2.3e-1 |
| formula | Formula function hypot (`formula.hypot`) | numpy | verified | 12 | 1 | 1 | 2.2e-4 |
| formula | Formula function if (`formula.if`) | numpy | verified | 12 | 1 | 1 | 0.0e+0 |
| formula | Formula function ismissing (`formula.ismissing`) | numpy | verified | 12 | 1 | 1 | 0.0e+0 |
| formula | Formula function log (`formula.log`) | numpy | verified | 12 | 1 | 1 | 0.0e+0 |
| formula | Formula function log10 (`formula.log10`) | numpy | verified | 12 | 1 | 1 | 2.5e-4 |
| formula | Formula function log1p (`formula.log1p`) | numpy | verified | 12 | 1 | 1 | 2.2e-4 |
| formula | Formula function log2 (`formula.log2`) | numpy | verified | 12 | 1 | 1 | 2.2e-4 |
| formula | Formula function max (`formula.max`) | numpy | verified | 12 | 1 | 1 | 0.0e+0 |
| formula | Formula function mean (`formula.mean`) | numpy | verified | 12 | 1 | 1 | 4.1e-3 |
| formula | Formula function min (`formula.min`) | numpy | verified | 12 | 1 | 1 | 0.0e+0 |
| formula | Formula function mod (`formula.mod`) | numpy | verified | 12 | 1 | 1 | 0.0e+0 |
| formula | Formula function rank (`formula.rank`) | numpy | verified | 12 | 1 | 1 | 0.0e+0 |
| formula | Formula function round (`formula.round`) | numpy | verified | 12 | 1 | 1 | 1.4e-4 |
| formula | Formula function rowcount (`formula.rowcount`) | numpy | verified | 12 | 1 | 1 | 0.0e+0 |
| formula | Formula function rowmax (`formula.rowmax`) | numpy | verified | 12 | 1 | 1 | 0.0e+0 |
| formula | Formula function rowmean (`formula.rowmean`) | numpy | verified | 12 | 1 | 1 | 1.8e-3 |
| formula | Formula function rowmin (`formula.rowmin`) | numpy | verified | 12 | 1 | 1 | 0.0e+0 |
| formula | Formula function rowstd (`formula.rowstd`) | numpy | verified | 12 | 1 | 1 | 3.2e-4 |
| formula | Formula function rowsum (`formula.rowsum`) | numpy | verified | 12 | 1 | 1 | 6.2e-3 |
| formula | Formula function sign (`formula.sign`) | numpy | verified | 12 | 1 | 1 | 0.0e+0 |
| formula | Formula function sin (`formula.sin`) | numpy | verified | 12 | 1 | 1 | 1.1e-4 |
| formula | Formula function sinh (`formula.sinh`) | numpy | verified | 12 | 1 | 1 | 2.9e-4 |
| formula | Formula function sqrt (`formula.sqrt`) | numpy | verified | 12 | 1 | 1 | 0.0e+0 |
| formula | Formula function sum (`formula.sum`) | numpy | verified | 12 | 1 | 1 | 8.2e-3 |
| formula | Formula function tan (`formula.tan`) | numpy | verified | 12 | 1 | 1 | 4.4e-4 |
| formula | Formula function tanh (`formula.tanh`) | numpy | verified | 12 | 1 | 1 | 1.1e-4 |
| formula | Formula function trunc (`formula.trunc`) | numpy | verified | 12 | 1 | 1 | 0.0e+0 |
| imbalance | SMOTE over-sampling (`smote`) | imblearn.over_sampling.SMOTE(k_neighbors, sampling_strategy) | verified | 13 | 2 | 1 | 0.0e+0 |
| import | CSV import: Dates (`import.dates`) | pandas.read_csv | verified | 13 | 2 | 1 | — |
| import | CSV import: Text encodings (`import.encodings`) | pandas.read_csv | verified | 13 | 1 | 1 | — |
| import | CSV import: Missing-value tokens (`import.missing_tokens`) | pandas.read_csv | verified | 12 | 1 | 1 | — |
| import | CSV import: Decimal and thousands separators (`import.number_formats`) | pandas.read_csv | verified | 13 | 1 | 1 | — |
| import | CSV import: Export → import round trip (`import.round_trip`) | pandas.read_csv | verified | 12 | 1 | 1 | — |
| import | CSV import: Column types (`import.types`) | pandas.read_csv | verified | 15 | 2 | 1 | — |
| missing | Drop rows with missing values (`drop_rows_missing`) | pandas.DataFrame.dropna(how, thresh, subset) | verified | 13 | 2 | 1 | 0.0e+0 |
| missing | Forward fill (`fill_forward`) | pandas.DataFrame.ffill(limit) / groupby().ffill | verified | 13 | 2 | 1 | 0.0e+0 |
| missing | Group-wise imputation (`impute_group`) | df.groupby(g)[c].transform('mean') learned on training rows | verified | 18 | 5 | 1 | 2.2e-4 |
| missing | KNN imputation (`impute_knn`) | sklearn.impute.KNNImputer(n_neighbors, weights, metric='nan_euclidean') | verified | 16 | 5 | 1 | 4.4e-6 |
| missing | Impute missing values (`impute_simple`) | sklearn.impute.SimpleImputer | verified | 15 | 4 | 1 | 2.1e-4 |
| missing | Interpolation (`interpolate_linear`) | pandas.Series.interpolate(method="values" \| "linear" \| "nearest", limit_area="inside") / ffill(limit_area="inside") | verified | 25 | 6 | 1 | 8.2e-4 |
| missing | Missing-value indicator (`missing_indicator`) | sklearn.impute.MissingIndicator(features='all') | verified | 12 | 1 | 1 | 0.0e+0 |
| normalization | Min-max scale (`scale_minmax`) | sklearn.preprocessing.MinMaxScaler | verified | 37 | 6 | 1 | 9.9e-1 |
| one_hot | One-hot encode (`one_hot`) | sklearn.preprocessing.OneHotEncoder(drop, min_frequency, handle_unknown) | verified | 18 | 5 | 1 | 0.0e+0 |
| other_encodings | Ordinal encode (`encode_ordinal`) | sklearn.preprocessing.OrdinalEncoder(categories, handle_unknown) | verified | 18 | 5 | 1 | 0.0e+0 |
| other_encodings | Group rare categories (`rare_group`) | — | verified | 14 | 4 | 1 | 0.0e+0 |
| other_encodings | Recode / merge categories (`recode`) | — | verified | 13 | 2 | 1 | 0.0e+0 |
| other_encodings | Target encode (`target_encode`) | sklearn.preprocessing.TargetEncoder(smooth, cv, shuffle, random_state) | verified | 18 | 5 | 1 | 6.6e-6 |
| outliers | Treat outliers (`outliers`) | — | verified | 24 | 8 | 1 | 4.4e-4 |
| outliers | Remove outlier rows (`outliers_remove_rows`) | — | verified | 32 | 13 | 1 | 0.0e+0 |
| reshape | Group and aggregate (`group_by`) | pandas.DataFrame.groupby(keys, sort=False).agg(...) | verified | 19 | 6 | 1 | 1.1e-3 |
| row_selection | Drop duplicate rows (`drop_duplicates`) | pandas.DataFrame.drop_duplicates(subset, keep) | verified | 12 | 2 | 1 | 0.0e+0 |
| row_selection | Filter rows by a condition (`filter_rows`) | — | verified | 12 | 2 | 1 | 0.0e+0 |
| row_selection | Sample rows (`sample_rows`) | pandas.DataFrame.sample(n \| frac, replace, random_state) | verified | 22 | 9 | 1 | 0.0e+0 |
| row_selection | Sort rows (`sort_rows`) | pandas.DataFrame.sort_values(kind="stable", na_position="last" \| "first") | verified | 15 | 4 | 1 | 0.0e+0 |
| scaling | Robust scale (`scale_robust`) | sklearn.preprocessing.RobustScaler | verified | 22 | 11 | 1 | 8.4e-4 |
| scaling | Standardize (z-score) (`scale_standard`) | sklearn.preprocessing.StandardScaler | verified | 17 | 6 | 1 | 4.3e-4 |
| split | Group split (`split_group`) | sklearn.model_selection.GroupShuffleSplit | verified | 20 | 3 | 1 | — |
| split | Temporal split (`split_temporal`) | time-ordered holdout | verified | 22 | 5 | 1 | — |
| split | Split train / test (`split_train_test`) | sklearn.model_selection.train_test_split(test_size, shuffle, stratify, random_state) | verified | 23 | 6 | 1 | — |
| split | Split train / validation / test (`split_train_val_test`) | — | verified | 39 | 7 | 1 | — |
| splits | Splits: Disjoint parts covering every row (`splits.disjoint`) | sklearn.model_selection / exact properties | verified | 11 | 1 | n/a | — |
| splits | Splits: No group across parts (`splits.groups`) | sklearn.model_selection / exact properties | verified | 11 | 1 | n/a | — |
| splits | Splits: Fitted steps learn from the training part only (`splits.no_leakage`) | sklearn.model_selection / exact properties | verified | 11 | 1 | n/a | 1.7e-3 |
| splits | Splits: Same seed, same split (`splits.seed`) | sklearn.model_selection / exact properties | verified | 11 | 1 | n/a | — |
| splits | Splits: Part sizes (rounding) (`splits.sizes`) | sklearn.model_selection / exact properties | verified | 11 | 1 | n/a | — |
| splits | Splits: Stratified class counts (`splits.stratification`) | sklearn.model_selection / exact properties | verified | 11 | 1 | n/a | — |
| splits | Splits: Temporal order (`splits.temporal`) | sklearn.model_selection / exact properties | verified | 11 | 1 | n/a | — |
| text | Trim / change case (`text_case`) | pandas Series.str.strip / lstrip / rstrip / lower / upper / title / capitalize / swapcase | verified | 39 | 6 | 1 | 0.0e+0 |
| text | Concatenate text columns (`text_concat`) | — | verified | 13 | 2 | 1 | 0.0e+0 |
| text | Count occurrences (`text_count`) | pandas Series.str.count(pattern) | verified | 14 | 3 | 1 | 0.0e+0 |
| text | Extract with a regular expression (`text_extract`) | — | verified | 12 | 1 | 1 | 0.0e+0 |
| text | Text length (`text_length`) | — | verified | 12 | 1 | 1 | 0.0e+0 |
| text | Text match (0/1) (`text_match`) | — | verified | 15 | 2 | 1 | 0.0e+0 |
| text | Replace text (`text_replace`) | — | verified | 14 | 3 | 1 | 0.0e+0 |
| transform | Add a row number (`add_row_index`) | — | verified | 12 | 1 | 1 | 0.0e+0 |
| transform | Bin values (`binning`) | sklearn.preprocessing.KBinsDiscretizer | verified | 23 | 7 | 1 | 0.0e+0 |
| transform | Change type (`cast`) | — | verified | 14 | 3 | 1 | 0.0e+0 |
| transform | Group statistics (per row) (`group_stats`) | df.groupby(g)[c].transform(stat) learned on training rows | verified | 45 | 8 | 1 | 2.3e-4 |
| transform | Logarithm (`log`) | numpy.log / log2 / log10 / log1p | verified | 26 | 5 | 1 | 2.1e-4 |
| transform | Polynomial and interaction features (`polynomial_features`) | sklearn.preprocessing.PolynomialFeatures(degree, interaction_only, include_bias=False) | verified | 26 | 5 | 1 | 4.0e-4 |
| transform | Rename a column (`rename_column`) | — | verified | 12 | 1 | 1 | 0.0e+0 |
| transform | Yeo-Johnson transform (`yeo_johnson`) | sklearn.preprocessing.PowerTransformer(method="yeo-johnson") | verified | 22 | 6 | 1 | 4.6e-2 |

## models (94)

| Component | Item | Reference | Status | Cases | Edge | Fuzz | Worst error / tolerance |
|---|---|---|---|---|---|---|---|
| calibrated | Calibrated classifier (`calibrated`) | sklearn.calibration.CalibratedClassifierCV (sigmoid / isotonic, ensemble) | verified | 15 | 3 | n/a | 1.3e-1 |
| calibration | Calibration isotonic (`calibration.isotonic`) | sklearn.calibration.CalibratedClassifierCV | verified | 14 | 3 | n/a | 1.1e-4 |
| calibration | Calibration sigmoid (`calibration.sigmoid`) | sklearn.calibration.CalibratedClassifierCV | verified | 13 | 2 | n/a | 1.6e-3 |
| dummy_classifier | Baseline: majority class (`dummy_classifier`) | sklearn.dummy.DummyClassifier(strategy='prior') | verified | 14 | 3 | n/a | 0.0e+0 |
| dummy_regressor | Baseline: constant regressor (`dummy_regressor`) | sklearn.dummy.DummyRegressor | verified | 17 | 4 | n/a | 9.8e-3 |
| gradient_boosting_classifier | Gradient boosting (classification) (`gradient_boosting_classifier`) | sklearn.ensemble.GradientBoostingClassifier | verified | 18 | 5 | n/a | 1.6e-6 |
| gradient_boosting_regressor | Gradient boosting (regression) (`gradient_boosting_regressor`) | sklearn.ensemble.GradientBoostingRegressor | verified | 19 | 6 | n/a | 8.5e-7 |
| isolation_forest | Isolation Forest (`isolation_forest`) | sklearn.ensemble.IsolationForest | verified | 13 | 1 | n/a | 8.5e-1 |
| kmeans | K-Means (`kmeans`) | sklearn.cluster.KMeans(algorithm='lloyd') | verified | 27 | 4 | n/a | 6.0e-6 |
| lasso | Lasso (`lasso`) | sklearn.linear_model.Lasso | verified | 25 | 8 | n/a | 3.2e-7 |
| linear_regression | Linear regression (OLS) (`linear_regression`) | sklearn.linear_model.LinearRegression | verified | 18 | 5 | n/a | 2.4e-4 |
| logistic_regression | Logistic regression (`logistic_regression`) | sklearn.linear_model.LogisticRegression; statsmodels Logit (inference) | verified | 48 | 12 | n/a | 4.3e-1 |
| mlp-activation | Activation elu (value and derivative) (`mlp-activation.elu`) | torch.nn.functional + torch.autograd | verified | 12 | 1 | 1 | 1.1e-4 |
| mlp-activation | Activation gelu (value and derivative) (`mlp-activation.gelu`) | torch.nn.functional + torch.autograd | verified | 12 | 1 | 1 | 1.4e-3 |
| mlp-activation | Activation hardswish (value and derivative) (`mlp-activation.hardswish`) | torch.nn.functional + torch.autograd | verified | 12 | 1 | 1 | 1.7e-4 |
| mlp-activation | Activation hardtanh (value and derivative) (`mlp-activation.hardtanh`) | torch.nn.functional + torch.autograd | verified | 12 | 1 | 1 | 0.0e+0 |
| mlp-activation | Activation leaky_relu (value and derivative) (`mlp-activation.leaky_relu`) | torch.nn.functional + torch.autograd | verified | 12 | 1 | 1 | 0.0e+0 |
| mlp-activation | Activation linear (value and derivative) (`mlp-activation.linear`) | torch.nn.functional + torch.autograd | verified | 12 | 1 | 1 | 0.0e+0 |
| mlp-activation | Activation mish (value and derivative) (`mlp-activation.mish`) | torch.nn.functional + torch.autograd | verified | 12 | 1 | 1 | 6.7e-4 |
| mlp-activation | Activation relu (value and derivative) (`mlp-activation.relu`) | torch.nn.functional + torch.autograd | verified | 12 | 1 | 1 | 0.0e+0 |
| mlp-activation | Activation selu (value and derivative) (`mlp-activation.selu`) | torch.nn.functional + torch.autograd | verified | 12 | 1 | 1 | 2.2e-4 |
| mlp-activation | Activation sigmoid (value and derivative) (`mlp-activation.sigmoid`) | torch.nn.functional + torch.autograd | verified | 12 | 1 | 1 | 1.1e-4 |
| mlp-activation | Activation silu (value and derivative) (`mlp-activation.silu`) | torch.nn.functional + torch.autograd | verified | 12 | 1 | 1 | 2.2e-4 |
| mlp-activation | Activation softplus (value and derivative) (`mlp-activation.softplus`) | torch.nn.functional + torch.autograd | verified | 12 | 1 | 1 | 2.1e-4 |
| mlp-activation | Activation softsign (value and derivative) (`mlp-activation.softsign`) | torch.nn.functional + torch.autograd | verified | 12 | 1 | 1 | 2.2e-4 |
| mlp-activation | Activation tanh (value and derivative) (`mlp-activation.tanh`) | torch.nn.functional + torch.autograd | verified | 12 | 1 | 1 | 2.2e-4 |
| mlp-init | Initialisation glorot_normal (`mlp-init.glorot_normal`) | torch.nn.init (distribution tests) | verified | 12 | 2 | n/a | 4.8e-1 |
| mlp-init | Initialisation glorot_uniform (`mlp-init.glorot_uniform`) | torch.nn.init (distribution tests) | verified | 12 | 2 | n/a | 4.0e-1 |
| mlp-init | Initialisation he_normal (`mlp-init.he_normal`) | torch.nn.init (distribution tests) | verified | 12 | 2 | n/a | 4.8e-1 |
| mlp-init | Initialisation he_uniform (`mlp-init.he_uniform`) | torch.nn.init (distribution tests) | verified | 12 | 2 | n/a | 4.0e-1 |
| mlp-init | Initialisation lecun_normal (`mlp-init.lecun_normal`) | torch.nn.init (distribution tests) | verified | 12 | 2 | n/a | 4.8e-1 |
| mlp-init | Initialisation lecun_uniform (`mlp-init.lecun_uniform`) | torch.nn.init (distribution tests) | verified | 12 | 2 | n/a | 4.0e-1 |
| mlp-init | Initialisation torch_default (`mlp-init.torch_default`) | torch.nn.init (distribution tests) | verified | 12 | 2 | n/a | 4.7e-1 |
| mlp-loss | Classification loss cross_entropy (value and gradient) (`mlp-loss.cross_entropy`) | torch.nn.functional | verified | 13 | 2 | 1 | 9.4e-5 |
| mlp-loss | Classification loss focal (value and gradient) (`mlp-loss.focal`) | torch.nn.functional | verified | 13 | 2 | 1 | 5.1e-5 |
| mlp-loss | Regression loss huber (value and gradient) (`mlp-loss.huber`) | torch.nn.functional | verified | 13 | 2 | 1 | 7.8e-5 |
| mlp-loss | Regression loss log_cosh (value and gradient) (`mlp-loss.log_cosh`) | torch.nn.functional | verified | 13 | 2 | 1 | 6.4e-5 |
| mlp-loss | Regression loss mae (value and gradient) (`mlp-loss.mae`) | torch.nn.functional | verified | 13 | 2 | 1 | 6.5e-5 |
| mlp-loss | Regression loss mse (value and gradient) (`mlp-loss.mse`) | torch.nn.functional | verified | 13 | 2 | 1 | 1.3e-4 |
| mlp-loss | Regression loss pinball (value and gradient) (`mlp-loss.pinball`) | torch.nn.functional | verified | 13 | 2 | 1 | 7.8e-5 |
| mlp-loss | Regression loss poisson (value and gradient) (`mlp-loss.poisson`) | torch.nn.functional | verified | 13 | 2 | 1 | 3.7e-4 |
| mlp-optimizer | Optimizer adadelta (`mlp-optimizer.adadelta`) | torch.optim | verified | 13 | 2 | n/a | 2.2e-4 |
| mlp-optimizer | Optimizer adagrad (`mlp-optimizer.adagrad`) | torch.optim | verified | 13 | 2 | n/a | 2.2e-4 |
| mlp-optimizer | Optimizer adam (`mlp-optimizer.adam`) | torch.optim | verified | 13 | 2 | n/a | 4.4e-4 |
| mlp-optimizer | Optimizer adamax (`mlp-optimizer.adamax`) | torch.optim | verified | 13 | 2 | n/a | 1.1e-4 |
| mlp-optimizer | Optimizer adamw (`mlp-optimizer.adamw`) | torch.optim | verified | 13 | 2 | n/a | 1.7e-3 |
| mlp-optimizer | Optimizer lbfgs (`mlp-optimizer.lbfgs`) | torch.optim | verified | 13 | 2 | n/a | 1.7e-1 |
| mlp-optimizer | Optimizer nadam (`mlp-optimizer.nadam`) | torch.optim | verified | 13 | 2 | n/a | 1.1e-4 |
| mlp-optimizer | Optimizer radam (`mlp-optimizer.radam`) | torch.optim | verified | 13 | 2 | n/a | 2.4e-4 |
| mlp-optimizer | Optimizer rmsprop (`mlp-optimizer.rmsprop`) | torch.optim | verified | 13 | 2 | n/a | 3.3e-4 |
| mlp-optimizer | Optimizer sgd (`mlp-optimizer.sgd`) | torch.optim | verified | 13 | 2 | n/a | 4.4e-2 |
| mlp-schedule | Learning-rate schedule cosine (`mlp-schedule.cosine`) | torch.optim.lr_scheduler | verified | 13 | 2 | 1 | 1.7e-3 |
| mlp-schedule | Learning-rate schedule cosine_restarts (`mlp-schedule.cosine_restarts`) | torch.optim.lr_scheduler | verified | 12 | 1 | 1 | 5.6e-4 |
| mlp-schedule | Learning-rate schedule exponential (`mlp-schedule.exponential`) | torch.optim.lr_scheduler | verified | 12 | 1 | 1 | 1.1e-3 |
| mlp-schedule | Learning-rate schedule linear (`mlp-schedule.linear`) | torch.optim.lr_scheduler | verified | 12 | 1 | 1 | 2.2e-3 |
| mlp-schedule | Learning-rate schedule one_cycle (`mlp-schedule.one_cycle`) | torch.optim.lr_scheduler | verified | 12 | 1 | 1 | 1.1e-3 |
| mlp-schedule | Learning-rate schedule plateau (`mlp-schedule.plateau`) | torch.optim.lr_scheduler | verified | 14 | 3 | 1 | 0.0e+0 |
| mlp-schedule | Learning-rate schedule step (`mlp-schedule.step`) | torch.optim.lr_scheduler | verified | 12 | 1 | 1 | 5.6e-4 |
| mlp-training | Batch normalisation (`mlp-training.batch_norm`) | torch.nn / torch.optim | verified | 11 | 1 | n/a | 1.3e-2 |
| mlp-training | Class weights (`mlp-training.class_weight`) | torch.nn / torch.optim | verified | 11 | 1 | n/a | 5.6e-6 |
| mlp-training | Dropout (`mlp-training.dropout`) | torch.nn / torch.optim | verified | 11 | 1 | n/a | 3.3e-6 |
| mlp-training | Early stopping (`mlp-training.early_stopping`) | torch.nn / torch.optim | verified | 11 | 1 | n/a | 4.4e-6 |
| mlp-training | End-to-end training (same weights and batches) (`mlp-training.end_to_end`) | torch.nn / torch.optim | verified | 11 | 1 | n/a | 4.9e-6 |
| mlp-training | L1 / L2 penalties (`mlp-training.penalties`) | torch.nn / torch.optim | verified | 11 | 1 | n/a | 1.4e-3 |
| mlp | Neural network (MLP) (`mlp`) | PyTorch nn.Linear stack + torch.optim (parity tests) | verified | 19 | 1 | n/a | 5.9e-1 |
| model-file | Pause → resume = uninterrupted training (`model-file.checkpoint`) | bitwise identity | verified | 12 | 2 | n/a | — |
| model-file | Predictions recomputed from the file in Python (`model-file.independent_read`) | NumPy / PyTorch | verified | 14 | 1 | n/a | 5.6e-2 |
| model-file | Save → load → predict (`model-file.save_load`) | bitwise identity | verified | 15 | 3 | n/a | — |
| prng | Jump function (named streams) (`prng.jump`) | the reference jump polynomial | verified | 12 | 1 | 1 | — |
| prng | SplitMix64 seeding (`prng.splitmix64`) | the reference vectors (Vigna) | verified | 12 | 1 | 1 | — |
| prng | Statistical quality of the stream (`prng.uniformity`) | statistical battery (SciPy) | verified | 11 | 1 | n/a | — |
| prng | xoshiro256** output stream (`prng.xoshiro256`) | the authors' reference vectors (Blackman & Vigna) | verified | 13 | 2 | 1 | — |
| protocol | Evaluation protocol group_kfold (`protocol.group_kfold`) | sklearn.model_selection.GroupKFold | verified | 11 | 1 | n/a | — |
| protocol | Evaluation protocol holdout (`protocol.holdout`) | sklearn.model_selection.train_test_split | verified | 11 | 1 | n/a | — |
| protocol | Evaluation protocol kfold (`protocol.kfold`) | sklearn.model_selection.KFold | verified | 11 | 1 | n/a | — |
| protocol | Evaluation protocol none (`protocol.none`) | fit on every row (no split) | verified | 11 | 1 | n/a | — |
| protocol | Evaluation protocol predefined (`protocol.predefined`) | sklearn.model_selection.PredefinedSplit | verified | 11 | 1 | n/a | — |
| protocol | Evaluation protocol repeated_kfold (`protocol.repeated_kfold`) | sklearn.model_selection.RepeatedKFold | verified | 11 | 1 | n/a | — |
| protocol | Evaluation protocol stratified_kfold (`protocol.stratified_kfold`) | sklearn.model_selection.StratifiedKFold | verified | 11 | 1 | n/a | — |
| protocol | Evaluation protocol temporal (`protocol.temporal`) | ordered hold-out (pandas sort + slice) | verified | 11 | 1 | n/a | — |
| protocol | Evaluation protocol time_series_cv (`protocol.time_series_cv`) | sklearn.model_selection.TimeSeriesSplit | verified | 11 | 1 | n/a | — |
| protocol | Evaluation protocol train_val_test (`protocol.train_val_test`) | sklearn.model_selection.train_test_split (twice) | verified | 11 | 1 | n/a | — |
| random_forest_classifier | Random forest (classification) (`random_forest_classifier`) | sklearn.ensemble.RandomForestClassifier | verified | 39 | 6 | n/a | 2.2e-7 |
| random_forest_regressor | Random forest (regression) (`random_forest_regressor`) | sklearn.ensemble.RandomForestRegressor | verified | 32 | 7 | n/a | 1.2e-6 |
| ridge | Ridge regression (`ridge`) | sklearn.linear_model.Ridge(solver='svd') | verified | 25 | 6 | n/a | 2.5e-4 |
| search | Grid search (`search.grid`) | sklearn.model_selection.GridSearchCV | verified | 11 | 1 | n/a | 7.2e-7 |
| search | Random search (`search.random`) | sklearn.model_selection.RandomizedSearchCV | verified | 11 | 1 | n/a | 2.2e-7 |
| tree-criterion | Tree criterion absolute_error (`tree-criterion.absolute_error`) | sklearn.tree (impurity) | verified | 12 | 1 | 1 | 1.3e-3 |
| tree-criterion | Tree criterion entropy (`tree-criterion.entropy`) | sklearn.tree (impurity) | verified | 13 | 2 | 1 | 3.8e-4 |
| tree-criterion | Tree criterion gini (`tree-criterion.gini`) | sklearn.tree (impurity) | verified | 13 | 2 | 1 | 3.3e-4 |
| tree-criterion | Tree criterion poisson (`tree-criterion.poisson`) | sklearn.tree (impurity) | verified | 12 | 1 | 1 | 3.4e-3 |
| tree-criterion | Tree criterion squared_error (`tree-criterion.squared_error`) | sklearn.tree (impurity) | verified | 12 | 1 | 1 | 9.1e-1 |
| tree-splitter | Tree splitter best (`tree-splitter.best`) | sklearn.tree | verified | 11 | 1 | n/a | 6.2e-4 |
| tree-splitter | Tree splitter random (`tree-splitter.random`) | sklearn.tree | verified | 11 | 1 | n/a | 5.1e-1 |

## predictions (46)

| Component | Item | Reference | Status | Cases | Edge | Fuzz | Worst error / tolerance |
|---|---|---|---|---|---|---|---|
| extrapolation | Mahalanobis distance flags (`extrapolation.mahalanobis`) | scipy.spatial.distance.mahalanobis + scipy.stats.chi2 | verified | 13 | 1 | 1 | 6.3e-2 |
| extrapolation | Feature-range flags (`extrapolation.ranges`) | numpy | verified | 13 | 1 | 1 | 0.0e+0 |
| intervals | Bootstrap confidence interval (`intervals.bootstrap`) | scipy.stats.bootstrap (same resamples) | verified | 12 | 2 | n/a | 1.0e-3 |
| intervals | Interval coverage by simulation (`intervals.coverage`) | simulation (binomial margin) | verified | 12 | 1 | n/a | 4.7e-1 |
| intervals | Wilson confidence interval (`intervals.wilson`) | statsmodels proportion_confint(method='wilson') | verified | 15 | 3 | 1 | 3.3e-4 |
| metrics | Accuracy (`accuracy`) | sklearn accuracy_score | verified | 50 | 17 | 2 | 0.0e+0 |
| metrics | ROC AUC (outlier scores) (`anomaly_roc_auc`) | sklearn roc_auc_score | verified | 16 | 3 | 1 | 7.0e-3 |
| metrics | Adjusted Rand index (`ari`) | sklearn adjusted_rand_score | verified | 32 | 7 | 1 | 1.1e-4 |
| metrics | Average precision (`average_precision`) | sklearn average_precision_score | verified | 30 | 10 | 1 | 4.4e-4 |
| metrics | Balanced accuracy (`balanced_accuracy`) | sklearn balanced_accuracy_score | verified | 50 | 17 | 2 | 0.0e+0 |
| metrics | Brier score (`brier`) | sklearn brier_score_loss | verified | 30 | 10 | 1 | 1.1e-4 |
| metrics | Davies–Bouldin (`davies_bouldin`) | sklearn davies_bouldin_score | verified | 32 | 7 | 1 | 3.7e-1 |
| metrics | Expected calibration error (`ece`) | Guo et al. (2017); binary: class-1 probability vs y | verified | 52 | 17 | 2 | 2.5e-4 |
| metrics | F1 (class 1) (`f1`) | sklearn f1_score (average='binary') | verified | 30 | 10 | 1 | 0.0e+0 |
| metrics | F1 (macro) (`f1_macro`) | sklearn f1_score(average='macro') | verified | 21 | 9 | 1 | 0.0e+0 |
| metrics | F1 (weighted) (`f1_weighted`) | sklearn f1_score(average='weighted') | verified | 21 | 9 | 1 | 1.1e-4 |
| metrics | Log loss (`log_loss`) | sklearn log_loss | verified | 50 | 17 | 2 | 3.3e-4 |
| metrics | Mean absolute error (`mae`) | sklearn mean_absolute_error | verified | 46 | 16 | 1 | 2.2e-4 |
| metrics | Mean absolute percentage error (%) (`mape`) | sklearn mean_absolute_percentage_error × 100 | verified | 46 | 16 | 1 | 5.4e-4 |
| metrics | Maximum error (`max_error`) | sklearn max_error | verified | 46 | 16 | 1 | 0.0e+0 |
| metrics | Matthews correlation (`mcc`) | sklearn matthews_corrcoef | verified | 50 | 17 | 2 | 0.0e+0 |
| metrics | Median absolute error (`median_absolute_error`) | sklearn median_absolute_error | verified | 46 | 16 | 1 | 0.0e+0 |
| metrics | Mean squared error (`mse`) | sklearn mean_squared_error | verified | 46 | 16 | 1 | 3.9e-4 |
| metrics | Share flagged as outliers (`outlier_share`) | — | verified | 16 | 3 | 1 | 0.0e+0 |
| metrics | Precision (class 1) (`precision`) | sklearn precision_score (average='binary') | verified | 31 | 10 | 1 | 0.0e+0 |
| metrics | Precision (macro) (`precision_macro`) | sklearn precision_score(average='macro') | verified | 21 | 9 | 1 | 5.6e-5 |
| metrics | Precision (weighted) (`precision_weighted`) | sklearn precision_score(average='weighted') | verified | 21 | 9 | 1 | 5.6e-5 |
| metrics | R² (`r2`) | sklearn r2_score | verified | 46 | 16 | 1 | 8.1e-4 |
| metrics | Recall (class 1) (`recall`) | sklearn recall_score (average='binary') | verified | 31 | 10 | 1 | 0.0e+0 |
| metrics | Recall (macro) (`recall_macro`) | sklearn recall_score(average='macro') | verified | 21 | 9 | 1 | 0.0e+0 |
| metrics | Recall (weighted) (`recall_weighted`) | sklearn recall_score(average='weighted') | verified | 21 | 9 | 1 | 0.0e+0 |
| metrics | Root mean squared error (`rmse`) | sklearn root_mean_squared_error | verified | 46 | 16 | 1 | 2.2e-4 |
| metrics | ROC AUC (`roc_auc`) | sklearn roc_auc_score | verified | 30 | 10 | 1 | 7.5e-3 |
| metrics | ROC AUC (one-vs-rest, macro) (`roc_auc_ovr`) | sklearn roc_auc_score(multi_class='ovr', average='macro') | verified | 21 | 9 | 1 | 1.0e-3 |
| metrics | Silhouette (`silhouette`) | sklearn silhouette_score | verified | 33 | 7 | 1 | 8.6e-3 |
| special-functions | χ² distribution (`special-functions.chi2_cdf`) | scipy.stats.chi2 | verified | 12 | 1 | 1 | 4.1e-1 |
| special-functions | Error function erf (`special-functions.erf`) | scipy.special.erf | verified | 12 | 1 | 1 | 6.0e-3 |
| special-functions | Normal quantile Φ⁻¹ (`special-functions.norm_ppf`) | scipy.stats.norm.ppf | verified | 12 | 1 | 1 | 6.0e-4 |
| special-functions | Student t distribution (`special-functions.t_cdf`) | scipy.stats.t | verified | 13 | 1 | 1 | 8.1e-3 |
| tests | p-value calibration under the null (`tests.calibration`) | simulation (KS uniformity) | verified | 12 | 1 | n/a | — |
| tests | Corrected resampled t-test (Nadeau–Bengio) (`tests.corrected_t`) | NumPy formula | verified | 12 | 1 | 1 | 1.7e-3 |
| tests | DeLong's test (`tests.delong`) | NumPy (Sun & Xu) and published examples | verified | 13 | 2 | 1 | 1.1e-1 |
| tests | McNemar's test (`tests.mcnemar`) | statsmodels mcnemar | verified | 14 | 3 | 1 | 1.0e-2 |
| tests | Paired t-test (`tests.paired_t`) | scipy.stats.ttest_rel | verified | 14 | 3 | 1 | 2.6e-3 |
| tests | Wilcoxon signed-rank test (`tests.wilcoxon`) | scipy.stats.wilcoxon | verified | 16 | 3 | 1 | 1.8e-3 |
| threshold | Probability threshold (`threshold.binary`) | numpy | verified | 14 | 3 | 1 | — |

## visualization (27)

| Component | Item | Reference | Status | Cases | Edge | Fuzz | Worst error / tolerance |
|---|---|---|---|---|---|---|---|
| anomaly_scores | Anomaly score histogram (`anomaly_scores`) | — | verified | 11 | 1 | n/a | 0.0e+0 |
| box_grouped | Box plots by group (`box_grouped`) | — | verified | 13 | 2 | n/a | 0.0e+0 |
| categorical_bars | Category counts (`categorical_bars`) | — | verified | 13 | 2 | n/a | 0.0e+0 |
| cluster_scatter | Clusters on two columns (`cluster_scatter`) | — | verified | 10 | 1 | n/a | — |
| coefficients | Coefficients (with confidence intervals) (`coefficients`) | — | verified | 11 | 1 | n/a | 2.0e-4 |
| confusion | Confusion matrix (`confusion`) | — | verified | 13 | 3 | n/a | 0.0e+0 |
| correlation_heatmap | Correlation matrix (`correlation_heatmap`) | — | verified | 13 | 2 | n/a | 6.7e-4 |
| display | Exported SVG shows the computed values (`display.svg_values`) | the chart's data (read back from the SVG) | verified | 15 | 2 | 1 | 9.9e-2 |
| elbow | Elbow (`elbow`) | — | verified | 12 | 1 | n/a | 1.0e-1 |
| grouped_bars | Grouped / stacked bars (`grouped_bars`) | — | verified | 11 | 1 | n/a | — |
| hexbin | Hexagonal binning (`hexbin`) | — | verified | 13 | 3 | n/a | 1.8e-3 |
| histogram | Histogram (`histogram`) | — | verified | 19 | 6 | n/a | 0.0e+0 |
| importances | Feature importances (`importances`) | — | verified | 13 | 3 | n/a | 3.1e-6 |
| learning_curve | Learning curve (`learning_curve`) | — | verified | 12 | 2 | n/a | 7.1e-6 |
| line | Line / run-sequence plot (`line`) | — | verified | 12 | 2 | n/a | 0.0e+0 |
| loss_curve | Training loss curve (`loss_curve`) | — | verified | 11 | 1 | n/a | 1.3e-6 |
| metric_bars | Metrics (train vs test) (`metric_bars`) | — | verified | 11 | 1 | n/a | 3.2e-6 |
| missing_bars | Missing values by column (`missing_bars`) | — | verified | 13 | 3 | n/a | — |
| pdp_ice | Partial dependence and ICE (`pdp_ice`) | — | verified | 14 | 4 | n/a | 2.5e-6 |
| pred_vs_actual | Predicted vs actual (`pred_vs_actual`) | — | verified | 13 | 3 | n/a | 0.0e+0 |
| pr | Precision–recall curve (`pr`) | — | verified | 14 | 3 | n/a | 1.8e-3 |
| reliability | Reliability diagram (calibration) (`reliability`) | — | verified | 16 | 4 | n/a | 5.8e-4 |
| residuals_vs_fitted | Residuals vs fitted (`residuals_vs_fitted`) | — | verified | 13 | 3 | n/a | 6.1e-4 |
| roc | ROC curve (`roc`) | — | verified | 14 | 3 | n/a | 1.1e-4 |
| scatter_trend | Scatter with colour, size and trend (`scatter_trend`) | — | verified | 12 | 2 | n/a | 2.2e-4 |
| silhouette | Silhouette plot (`silhouette`) | — | verified | 11 | 1 | n/a | 2.1e-3 |
| threshold | Precision, recall and F1 vs threshold (`threshold`) | — | verified | 13 | 3 | n/a | 1.8e-3 |
