# For scikit-learn users

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## For scikit-learn users

SpinoML follows scikit-learn for its models, its preprocessing steps and its metrics, with names you know. Four habits change:

- A training measures the model. `train` replaces `train_test_split`, `fit` and the metrics. There is no separate `fit` to call.
- A trained model is a whole `Pipeline`: it holds its preparation steps, with the values they learned. `predict` takes new rows as they are, and there is no `transform` to call before.
- Names are in camelCase: `n_estimators` becomes `nEstimators`, `max_depth` becomes `maxDepth`.
- Everything is awaited: the computations run on worker threads.

```ts
import { DataScript, Dataset, RandomForestClassifier } from "spinoml";

const dataset = await Dataset.load("customers.csv");
const script = new DataScript("Prepare")
  .add("impute_simple", { columns: ["income"], strategy: "median" })
  .add("one_hot", { columns: ["city"] });
const result = await new RandomForestClassifier({ nEstimators: 200, maxDepth: 8 }).train("churned", dataset, { script, features: { include: ["age", "income", "city"] }, seed: 42 });
console.log(result.summary.test);
const output = await result.model.predict({ age: 42, income: 38000, city: "Paris" });
console.log(output.predictions, output.proba);
```

### Methods

| scikit-learn, pandas | SpinoML |
|---|---|
| `pd.read_csv(file)` | `await Dataset.load(file)` |
| `pd.DataFrame(records)` | `await Dataset.fromRows(records)` |
| `df.describe()`, `df.corr()` | `dataset.profile`, `dataset.correlations()` |
| `Pipeline`, `ColumnTransformer` | `DataScript`: each step names its columns |
| `train_test_split(X, y, test_size=0.2)`, then `fit` | `await model.train(target, dataset, { protocol: { kind: "holdout", test: 0.2 } })` |
| `cross_validate(model, X, y, cv=5)` | `await model.train(target, dataset, { protocol: { kind: "kfold", nFolds: 5 } })` |
| `model.fit(X, y)` on every row | `await model.train(target, dataset, { protocol: { kind: "none" } })` |
| `GridSearchCV`, `RandomizedSearchCV` | `await model.search(target, dataset, { spaces, strategy: "grid" })`, or `"random"` |
| `model.predict(X)`, `model.predict_proba(X)` | `const { predictions, proba } = await result.model.predict(rows)` |
| `model.coef_`, `model.feature_importances_` | `result.introspection` |
| `permutation_importance(model, X, y)` | `train(…, { permutationImportance: { nRepeats: 5 } })`, then `result.permutationImportance` |
| `joblib.dump(model, file)`, `joblib.load(file)` | `await result.model.save(file)`, `await Model.load(file)` |
| `random_state=42` | `seed: 42`: in `train` for the split, in the model's parameters for the model |

### What is the same, and what is not

Computations without randomness give scikit-learn's numbers: this is [tested, number by number](llms/accuracy.md). Random ones (a forest, k-means' first centres, a split) use SpinoML's own generator: the same seed gives the same result in SpinoML everywhere, but not scikit-learn's draws.

`LogisticRegression` goes further than scikit-learn's default settings: it reaches the exact solution even when the columns are not scaled, where scikit-learn stops before it with a `ConvergenceWarning`. To compare, scale the columns, or give scikit-learn `solver="newton-cholesky"`.

A row whose target is missing is left out, and **warnings** says how many: scikit-learn throws an error.

### Models and their parameters

A parameter that is not in the table has the same name, in camelCase. `random_state` is **seed** everywhere.

- `LinearRegression`: `sklearn.linear_model.LinearRegression` (inference: not in scikit-learn; confidenceLevel: not in scikit-learn)
- `Ridge`: `sklearn.linear_model.Ridge` (alphaSelection: the class `RidgeCV`; alphas: `alphas` of `RidgeCV`)
- `Lasso`: `sklearn.linear_model.Lasso` (alphaSelection: the class `LassoCV`; nAlphas: `n_alphas` of `LassoCV`; eps: `eps` of `LassoCV`; cvFolds: `cv` of `LassoCV`; seed: `random_state`)
- `LogisticRegression`: `sklearn.linear_model.LogisticRegression` (threshold: not in scikit-learn; maxIterProx: `max_iter`, for the solvers of the L1 and elastic net penalties; confidenceLevel: not in scikit-learn)
- `RandomForestRegressor`: `sklearn.ensemble.RandomForestRegressor` (maxFeaturesValue: `max_features`, as a number; splitter: not in scikit-learn; seed: `random_state`)
- `RandomForestClassifier`: `sklearn.ensemble.RandomForestClassifier` (maxFeaturesValue: `max_features`, as a number; splitter: not in scikit-learn; seed: `random_state`)
- `GradientBoostingRegressor`: `sklearn.ensemble.GradientBoostingRegressor` (maxFeaturesValue: `max_features`, as a number; seed: `random_state`)
- `GradientBoostingClassifier`: `sklearn.ensemble.GradientBoostingClassifier` (maxFeaturesValue: `max_features`, as a number; seed: `random_state`)
- `KMeans`: `sklearn.cluster.KMeans` (seed: `random_state`)
- `IsolationForest`: `sklearn.ensemble.IsolationForest` (seed: `random_state`)
- `DummyRegressor`: `sklearn.dummy.DummyRegressor`
- `DummyClassifier`: `sklearn.dummy.DummyClassifier`
- `CalibratedClassifier`: `sklearn.calibration.CalibratedClassifierCV` (baseAlgorithm: `estimator`; baseParams: the parameters of `estimator`; cvFolds: `cv`)

### Preprocessing

Each step is a function of `spinoml/preprocessing`, and an operation of a script.

- `oneHot` (`one_hot`): `sklearn.preprocessing.OneHotEncoder(drop, min_frequency, handle_unknown)`
- `encodeOrdinal` (`encode_ordinal`): `sklearn.preprocessing.OrdinalEncoder(categories, handle_unknown)`
- `targetEncode` (`target_encode`): `sklearn.preprocessing.TargetEncoder(smooth, cv, shuffle, random_state)`
- `scaleMinmax` (`scale_minmax`): `sklearn.preprocessing.MinMaxScaler`
- `scaleStandard` (`scale_standard`): `sklearn.preprocessing.StandardScaler`
- `scaleRobust` (`scale_robust`): `sklearn.preprocessing.RobustScaler`
- `yeoJohnson` (`yeo_johnson`): `sklearn.preprocessing.PowerTransformer(method="yeo-johnson")`
- `binning` (`binning`): `sklearn.preprocessing.KBinsDiscretizer`
- `polynomialFeatures` (`polynomial_features`): `sklearn.preprocessing.PolynomialFeatures(degree, interaction_only, include_bias=False)`
- `imputeSimple` (`impute_simple`): `sklearn.impute.SimpleImputer`
- `imputeKnn` (`impute_knn`): `sklearn.impute.KNNImputer(n_neighbors, weights, metric='nan_euclidean')`
- `missingIndicator` (`missing_indicator`): `sklearn.impute.MissingIndicator(features='all')`
- `splitTrainTest` (`split_train_test`): `sklearn.model_selection.train_test_split(test_size, shuffle, stratify, random_state)`
- `splitGroup` (`split_group`): `sklearn.model_selection.GroupShuffleSplit`
