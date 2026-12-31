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

## Methods {#methods}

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

## What is the same, and what is not {#differences}

Computations without randomness give scikit-learn's numbers: this is [tested, number by number](#/docs/accuracy). Random ones (a forest, k-means' first centres, a split) use SpinoML's own generator: the same seed gives the same result in SpinoML everywhere, but not scikit-learn's draws.

`LogisticRegression` goes further than scikit-learn's default settings: it reaches the exact solution even when the columns are not scaled, where scikit-learn stops before it with a `ConvergenceWarning`. To compare, scale the columns, or give scikit-learn `solver="newton-cholesky"`.

A row whose target is missing is left out, and **warnings** says how many: scikit-learn throws an error.

## Models and their parameters {#models}

A parameter that is not in the table has the same name, in camelCase. `random_state` is **seed** everywhere.

{{sklearn-models}}

## Preprocessing {#preprocessing}

Each step is a function of `spinoml/preprocessing`, and an operation of a script.

{{sklearn-functions}}
