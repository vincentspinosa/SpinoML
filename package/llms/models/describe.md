# Models as data

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## MODEL_CLASSES

`MODEL_CLASSES` is an object (not a function): each algorithm id gives its model class, to create a model from an id known only at run time. `new MODEL_CLASSES.logistic_regression()` is `new LogisticRegression()`.

Properties and methods:
- **[algorithmId]** (`new (params?) => Model`): A model class, for each id of `Model.list({ includeBaselines: true })` (for example `logistic_regression`, `random_forest_classifier`, `kmeans`).

Example:
```ts
import { MODEL_CLASSES } from "spinoml/models";

const algorithmIds = Object.keys(MODEL_CLASSES);
const modelClass = MODEL_CLASSES.kmeans!;
const model = new modelClass();
console.log(algorithmIds.length, model.algorithmId);
```

## describeModel

Gives what a model does and every setting with its type, default, limits, choices and help text: build a settings form in your own interface from it.

Signature:
```ts
function describeModel(model: string): ModelInfo;
```

Parameters:
- **model** (`string`; required): The id of the algorithm, or the name of its class: `"random_forest_classifier"` or `"RandomForestClassifier"`.
  - `"linear_regression"`: `LinearRegression`.
  - `"ridge"`: `Ridge`.
  - `"lasso"`: `Lasso`.
  - `"logistic_regression"`: `LogisticRegression`.
  - `"random_forest_regressor"`: `RandomForestRegressor`.
  - `"random_forest_classifier"`: `RandomForestClassifier`.
  - `"gradient_boosting_regressor"`: `GradientBoostingRegressor`.
  - `"gradient_boosting_classifier"`: `GradientBoostingClassifier`.
  - `"mlp"`: `MLP`.
  - `"kmeans"`: `KMeans`.
  - `"isolation_forest"`: `IsolationForest`.
  - `"dummy_regressor"`: `DummyRegressor` (a baseline).
  - `"dummy_classifier"`: `DummyClassifier` (a baseline).
  - `"calibrated"`: `CalibratedClassifier`.

Returns:
- **result** (`ModelInfo`): The description.
  - **algorithmId** (`string`): Its id.
    - (Its values: above, under describeModel › model.)
  - **label** (`string`): Its name, to show.
  - **family** (`string`): What it does.
    - `"regression"`: Predicts a quantity.
    - `"classification"`: Predicts a class.
    - `"clustering"`: Makes groups of rows, without a target.
    - `"anomaly"`: Finds unusual rows, without a target.
  - **summary** (`string`): What it does.
  - **reference, notes** (`string | null`): What it was tested against, and what to know.
  - **needsTarget** (`boolean`): Whether it needs a column to predict.
  - **baseline** (`boolean`): Whether it is a baseline.
  - **scaleSensitive** (`boolean`): Whether its columns should be on similar scales.
  - **parameters** (`ParameterInfo[]`): Its settings.
    - (Its fields: in llms/data/functions.md, under describeOperation › result › parameters.)

Example:
```ts
import { describeModel } from "spinoml/models";

const modelInfo = describeModel("random_forest_classifier");
for (const parameter of modelInfo.parameters) console.log(parameter.label, parameter.type, parameter.default);
```
