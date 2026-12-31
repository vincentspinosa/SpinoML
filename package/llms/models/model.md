# Model

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## Model

```ts
import { Model } from "spinoml/models";
```

`Model` is the class every model class extends (`LogisticRegression`, `RandomForestClassifier`, `KMeans`…): its methods are documented once, here. A Model is an algorithm and its parameters, not trained yet.

- **train** trains the model, measures it on rows it has not seen, and returns a `TrainingRun`; awaiting it gives a `TrainingResult`.
- **search** runs a hyperparameter search.
- **preflight** says what would stop a training, without running it.
- **saveConfig** and `Model.fromConfig` write and read a model configuration file (the algorithm and its settings, without a training).
- `Model.load` reads a trained model file and `Model.fromJSON` a trained model from memory (`TrainedModel`); `Model.list` and `Model.fitting` list the algorithms.

Example:
```ts
import { LogisticRegression, Model } from "spinoml/models";
import { Dataset } from "spinoml/data";

const trainingDataset = await Dataset.load("customers.csv");
const features = { include: ["age", "visits", "purchases"] };
const model = new LogisticRegression();
const result = await model.train("churned", trainingDataset, { features });
console.log(result.summary);
await result.model.save("churn_model.json");
const trainedModel = await Model.load("churn_model.json");
console.log(trainedModel.featureNames);
```

## Model › Instantiate

Use a model class (`new LogisticRegression({ C: 0.5 })`), or `new Model(algorithmId, params)` with the algorithm's id: both make the same model. Unknown parameters and invalid values throw `OptionError` at once. A model is also read from a configuration file with `Model.fromConfig`.

Signature:
```ts
new Model(algorithmId: string, params?: Record<string, unknown>);
```

Parameters:
- **algorithmId** (`string`; required): The algorithm's id, for example "logistic_regression".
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
- **params** (`Record<string, unknown>`; optional, default `{}`): The settings of the model, by name: they are on the page of its class.

Properties and methods:
- **algorithmId** (`string`): The algorithm's id.
- **label** (`string`): The algorithm's name.
- **params** (`Readonly<Record<string, unknown>>`): Every parameter in force, the defaults filled in.
- **pausable** (`boolean`): Its training can pause: the MLP trained in epochs (not L-BFGS, more than one epoch).
- `train(target, data, options?): TrainingRun`: Train the model. See llms/models/train.md.
- `search(target, data, options): SearchRun`: Search hyperparameters. See llms/models/search.md.
- `preflight(target, data, options?): Promise<PreflightReport>`: What would stop a training.
- `saveConfig(file: string): Promise<string>`: Write the model configuration file.
- `toConfig(): Record<string, unknown>`: The configuration file's object.
- `static fromJSON(value: unknown): Promise<TrainedModel>`: Read a trained model from memory.
- `static list(options?): AlgorithmInfo[]`: Every algorithm.
- `static fitting(answer, data): AlgorithmInfo[]`: The algorithms for a question on a dataset.
- `static fromConfig(file): Promise<Model>`: Read a model configuration file.
- `static load(file: string): Promise<TrainedModel>`: Read a trained model file.
- `static preflight(target, data, options): Promise<PreflightReport>`: The pre-flight, for a Model or an algorithm id.

Example:
```ts
import { Model } from "spinoml/models";

const model = new Model("logistic_regression", { C: 0.5 });
console.log(model.label, model.params);
```

## Model › preflight

Checks this training without running it: what stops the training, the dataset's problems, the memory estimate and the task. Nothing is trained.

Signature:
```ts
preflight(target: string | number | null | undefined, data: string | Dataset, options?: TrainOptions): Promise<PreflightReport>;
```

Parameters:
- **target** (`string | number | null | undefined`; required): The column to predict. A column name or 0-based index. `null`: no target (the unsupervised algorithms: clustering, anomaly detection). A target given to them is not shown to the model: it is only compared with what the model found (metrics `ari` and `anomaly_roc_auc`). `undefined`: the training configuration's target, else the dataset's target role.
- **data** (`string | Dataset`; required): The training data: a Dataset, or a file's path.
- **options** (`TrainOptions`; optional, default `{}`): The training's options.
  - **task** (`"auto" | "regression" | "classification"`; optional, default `"auto"`): What the target holds. A column of whole numbers can hold a quantity or a class. A regressor or a classifier decides by itself; only `MLP` needs the choice.
    - `"auto"`: Decided by the type of the target and by the model.
    - `"regression"`: Quantities.
    - `"classification"`: Classes.
  - **features** (`{ include: Array<string | number> } | { exclude: Array<string | number> }`; optional, default every column with the role `"feature"`): The columns the model learns from.
    - **include** (`Array<string | number>`; optional): Only these columns: names, or numbers from 0.
    - **exclude** (`Array<string | number>`; optional): Every feature but these. Give **include** or **exclude**, not both.
  - **validationData** (`string | Dataset`; optional): Measure the model on this dataset instead of splitting. A `Dataset`, or the path of a file, with the columns of the training data. Give it as it was imported: it is prepared by the steps of the training, with the values learned on the training data. Data that look already prepared are refused.
  - **protocol** (`ProtocolOptions`; optional, default 20 % of the rows, or `"none"` without a target): How the model is measured.
    - (Its fields: in llms/models/train.md, under Model › train › options › protocol.)
  - **seed** (`string | number | bigint`; optional, default `"0"`): The seed of the split and of the steps of the script. Digits only; the same seed gives the same split. A model that draws random numbers (`RandomForestClassifier`, `KMeans`, `MLP`…) has its own **seed**, among its parameters.
  - **baselines** (`boolean`; optional, default `true`): Also measure a model that learns nothing, on the same rows. It always answers the mean, or the most frequent class. A model worth keeping does better: see **baselineSummary** of the result.
  - **permutationImportance** (`boolean | object | null`; optional, default `null`): Measure how much the model uses each column. The values of a column are shuffled, and the drop of the score is measured on rows the model has not seen. The result is in **permutationImportance**.
    - `true`: With the settings below by default.
    - `false`: Not computed.
    - `null`: Not computed.
    - **nRepeats** (`number`; optional, default `5`): How many times each column is shuffled. A whole number ≥ 1.
    - **scoring** (`string`; optional, default `"auto"`): The score whose drop is measured.
      - `"auto"`: R² for a regression, the accuracy for a classification.
      - `"r2"`: R² (regression).
      - `"neg_mean_absolute_error"`: Minus the mean absolute error (regression).
      - `"neg_root_mean_squared_error"`: Minus the root mean squared error (regression).
      - `"accuracy"`: The accuracy (classification).
      - `"balanced_accuracy"`: The balanced accuracy (classification).
      - `"neg_log_loss"`: Minus the log-loss (classification, with probabilities).
      - `"roc_auc"`: The ROC AUC (two classes).
    - **seed** (`string | number | bigint`; optional, default the seed of the training): The seed of the shuffles: digits only.
  - **script** (`DataScript | string | object`; optional): The preparation of the data, learned again inside every training part. A `DataScript`, the path of its file, or its object. The model keeps its steps, with the values that they learned, and applies them to new rows: see [Give new data as they are](llms/models/predict.md). When the dataset went through other steps before, the model keeps them too.
  - **config** (`string | object`; optional): The settings of an earlier training, applied first. What `result.saveTrainingConfig` wrote (a path), or what `result.toTrainingConfig()` gives. The options you write win over it. The settings of the model are not in it: `model.saveConfig` writes them.
  - **signal** (`AbortSignal`; optional): Stops the training when it is aborted. The run then throws `CancelledError`.
  - **onProgress** (`(progress: TrainingProgress) => void`; optional): A function called with the progress. The same as `run.on("progress", …)`.
    - (Its fields: in llms/models/train.md, under Model › train › options › onProgress.)

Returns:
- **result** (`Promise<PreflightReport>`): What the pre-flight found.
  - **ok** (`boolean`): true: nothing stops the training.
  - **blockers** (`object[]`): What stops it.
    - **id** (`string`): Which problem.
      - `"target"`: The model needs a column to predict.
      - `"task"`: Say whether the target holds classes or quantities (**task**).
      - `"fit"`: The model does not do this task.
      - `"features"`: There is no column to learn from.
      - `"non_numeric"`: Some columns are not numbers: encode them, or leave them out.
    - **text** (`string`): The message to show.
  - **datasetProblems** (`object[]`): What to look at in the data. It does not stop the training.
    - **id** (`string`): Which problem.
      - `"missing"`: Missing values.
      - `"non_numeric"`: Columns that are not numbers.
      - `"unscaled"`: Columns on very different scales, for a model that is sensitive to them.
      - `"imbalance"`: A class with few rows.
      - `"target-missing"`: Rows where the target is missing: they are left out, with a warning.
      - `"target-single"`: The target has only one value: there is nothing to learn.
      - `"size"`: The dataset is large: the training may be slow, or lack memory.
    - **text** (`string`): The message to show.
  - **memory** (`object`): The memory the training needs.
    - **size** (`string`): The estimate, such as `12 MiB`.
    - **warning** (`string | null`): What to know when it is large.
  - **task** (`"regression" | "classification" | "unsupervised" | null`): The task the training would do.
    - `"regression"`: Predict a quantity.
    - `"classification"`: Predict a class.
    - `"unsupervised"`: No target.
    - `null`: It can't be decided: give **task**.

Example:
```ts
import { LogisticRegression } from "spinoml/models";

const model = new LogisticRegression();
const preflightReport = await model.preflight("churned", "customers.csv");
console.log(preflightReport.ok, preflightReport.blockers, preflightReport.datasetProblems);
```

## Model › saveConfig

Writes a `spinoml-model-config` file: the algorithm and its settings, no data. `Model.fromConfig` reads it. `.json` is added to a name without an extension.

Signature:
```ts
saveConfig(file: string): Promise<string>;
```

Parameters:
- **file** (`string`; required): The path to write.

Returns:
- **result** (`Promise<string>`): The path written.

Example:
```ts
import { LogisticRegression } from "spinoml/models";

const model = new LogisticRegression({ C: 2, penalty: "l1" });
const writtenPath = await model.saveConfig("logistic_config.json");
console.log(writtenPath);
```

## Model › toConfig

```ts
import { LogisticRegression } from "spinoml/models";
```

Gives the object **saveConfig** writes, to store it without a file (in a database, for example). `Model.fromConfig` reads it.

Signature:
```ts
toConfig(): Record<string, unknown>;
```

Returns:
- **result** (`Record<string, unknown>`): The configuration.

Example:
```ts
import { LogisticRegression, Model } from "spinoml/models";

const storedText = JSON.stringify(new LogisticRegression({ C: 2 }).toConfig());
const model = await Model.fromConfig(JSON.parse(storedText));
console.log(model.params);
```

## Model › list

The 12 algorithms, with the 2 baselines when asked.

Signature:
```ts
static list(options?: { includeBaselines?: boolean }): AlgorithmInfo[];
```

Parameters:
- **options** (`{ includeBaselines?: boolean }`; optional, default `{}`): What is listed.
  - **includeBaselines** (`boolean`; optional, default `false`): Add the dummy classifier and regressor.

Returns:
- **result** (`AlgorithmInfo[]`): One entry per algorithm.
  - **algorithmId** (`string`): Its id.
    - (Its values: above, under Model › Instantiate › algorithmId.)
  - **label** (`string`): Its name, to show.
  - **family** (`string`): What it does.
    - `"regression"`: Predicts a quantity.
    - `"classification"`: Predicts a class.
    - `"clustering"`: Makes groups of rows, without a target.
    - `"anomaly"`: Finds unusual rows, without a target.
  - **needsTarget** (`boolean`): Whether it needs a column to predict.
  - **baseline** (`boolean`): Whether it is a baseline, a model that learns nothing.

Example:
```ts
import { Model } from "spinoml/models";

const algorithms = Model.list({ includeBaselines: true });
console.log(algorithms.map((algorithm) => algorithm.algorithmId));
```

## Model › fitting

The algorithms that fit what you want to predict, when the dataset has a column that fits it. Use it to offer a choice of models in your interface.

Signature:
```ts
static fitting(answer: "number" | "category" | "yesno" | "none", data: Dataset): AlgorithmInfo[];
```

Parameters:
- **answer** (`"number" | "category" | "yesno" | "none"`; required): What you want to predict.
  - `"number"`: A quantity: the regressors.
  - `"category"`: A category: the classifiers.
  - `"yesno"`: Yes or no: the classifiers.
  - `"none"`: Nothing: the clustering and anomaly models.
- **data** (`Dataset`; required): The dataset.

Returns:
- **result** (`AlgorithmInfo[]`): The algorithms that fit.
  - (Its fields: above, under Model › list › result.)

Example:
```ts
import { Model } from "spinoml/models";
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
const algorithms = Model.fitting("yesno", dataset);
console.log(algorithms.map((algorithm) => algorithm.label));
```

## Model › fromConfig

Reads a `spinoml-model-config` file (written by **saveConfig**): its algorithm and the settings in force. The file can also be a ZIP that holds one file of this kind.

Signature:
```ts
static fromConfig(file: string | Record<string, unknown>): Promise<Model>;
```

Parameters:
- **file** (`string | Record<string, unknown>`; required): The file's path, or its object.

Returns:
- **result** (`Promise<Model>`): The model (not trained).

Example:
```ts
import { Model } from "spinoml/models";

const features = { include: ["age", "visits", "purchases"] };
const model = await Model.fromConfig("logistic_config.json");
const result = await model.train("churned", "customers.csv", { features });
console.log(result.summary);
```

## Model › load

Reads a model file (`spinoml-model`, written by `TrainedModel.save`). The file is never changed. Returns a [TrainedModel](llms/models/predict.md). The file can also be a ZIP that holds one file of this kind.

Signature:
```ts
static load(file: string): Promise<TrainedModel>;
```

Parameters:
- **file** (`string`; required): The model file's path.

Returns:
- **result** (`Promise<TrainedModel>`): The trained model.

Example:
```ts
import { Model } from "spinoml/models";

const trainedModel = await Model.load("churn_model.json");
const predictions = await trainedModel.predict("new_customers.csv");
console.log(predictions.predictions);
```

## Model › fromJSON

```ts
import { Model } from "spinoml/models";
```

Reads a trained model kept outside a file, such as in a database or object storage. Returns a [TrainedModel](llms/models/predict.md). See [Store models and datasets](llms/integrate/storage.md).

Signature:
```ts
static fromJSON(value: unknown): Promise<TrainedModel>;
```

Parameters:
- **value** (`unknown`; required): The object `trainedModel.toJSON()` gives, its JSON text, or the model file's bytes.

Returns:
- **result** (`Promise<TrainedModel>`): The trained model.

Example:
```ts
import { LogisticRegression, Model } from "spinoml/models";

const features = { include: ["age", "visits", "purchases"] };
const result = await new LogisticRegression().train("churned", "customers.csv", { features });
const storedText = JSON.stringify(result.model.toJSON());
const trainedModel = await Model.fromJSON(storedText);
console.log(trainedModel.featureNames);
```

## Model › preflight (static)

The same as the **preflight** method, with the model given in `options.model`.

Signature:
```ts
static preflight(target: string | number | null | undefined, data: string | Dataset, options: TrainOptions & { model: Model | string }): Promise<PreflightReport>;
```

Parameters:
- **target** (`string | number | null | undefined`; required): The column to predict. A column name or 0-based index. `null`: no target (the unsupervised algorithms: clustering, anomaly detection). A target given to them is not shown to the model: it is only compared with what the model found (metrics `ari` and `anomaly_roc_auc`). `undefined`: the training configuration's target, else the dataset's target role.
- **data** (`string | Dataset`; required): The training data: a Dataset, or a file's path.
- **options** (`TrainOptions & { model: Model | string }`; required): The model (required) and the training's options.
  - **model** (`Model | string`; required): A Model, or an algorithm id.
  - **task** (`"auto" | "regression" | "classification"`; optional, default `"auto"`): What the target holds. A column of whole numbers can hold a quantity or a class. A regressor or a classifier decides by itself; only `MLP` needs the choice.
    - `"auto"`: Decided by the type of the target and by the model.
    - `"regression"`: Quantities.
    - `"classification"`: Classes.
  - **features** (`{ include: Array<string | number> } | { exclude: Array<string | number> }`; optional, default every column with the role `"feature"`): The columns the model learns from.
    - **include** (`Array<string | number>`; optional): Only these columns: names, or numbers from 0.
    - **exclude** (`Array<string | number>`; optional): Every feature but these. Give **include** or **exclude**, not both.
  - **validationData** (`string | Dataset`; optional): Measure the model on this dataset instead of splitting. A `Dataset`, or the path of a file, with the columns of the training data. Give it as it was imported: it is prepared by the steps of the training, with the values learned on the training data. Data that look already prepared are refused.
  - **protocol** (`ProtocolOptions`; optional, default 20 % of the rows, or `"none"` without a target): How the model is measured.
    - (Its fields: in llms/models/train.md, under Model › train › options › protocol.)
  - **seed** (`string | number | bigint`; optional, default `"0"`): The seed of the split and of the steps of the script. Digits only; the same seed gives the same split. A model that draws random numbers (`RandomForestClassifier`, `KMeans`, `MLP`…) has its own **seed**, among its parameters.
  - **baselines** (`boolean`; optional, default `true`): Also measure a model that learns nothing, on the same rows. It always answers the mean, or the most frequent class. A model worth keeping does better: see **baselineSummary** of the result.
  - **permutationImportance** (`boolean | object | null`; optional, default `null`): Measure how much the model uses each column. The values of a column are shuffled, and the drop of the score is measured on rows the model has not seen. The result is in **permutationImportance**.
    - `true`: With the settings below by default.
    - `false`: Not computed.
    - `null`: Not computed.
    - **nRepeats** (`number`; optional, default `5`): How many times each column is shuffled. A whole number ≥ 1.
    - **scoring** (`string`; optional, default `"auto"`): The score whose drop is measured.
      - (Its values: above, under Model › preflight › options › permutationImportance › scoring.)
    - **seed** (`string | number | bigint`; optional, default the seed of the training): The seed of the shuffles: digits only.
  - **script** (`DataScript | string | object`; optional): The preparation of the data, learned again inside every training part. A `DataScript`, the path of its file, or its object. The model keeps its steps, with the values that they learned, and applies them to new rows: see [Give new data as they are](llms/models/predict.md). When the dataset went through other steps before, the model keeps them too.
  - **config** (`string | object`; optional): The settings of an earlier training, applied first. What `result.saveTrainingConfig` wrote (a path), or what `result.toTrainingConfig()` gives. The options you write win over it. The settings of the model are not in it: `model.saveConfig` writes them.
  - **signal** (`AbortSignal`; optional): Stops the training when it is aborted. The run then throws `CancelledError`.
  - **onProgress** (`(progress: TrainingProgress) => void`; optional): A function called with the progress. The same as `run.on("progress", …)`.
    - (Its fields: in llms/models/train.md, under Model › train › options › onProgress.)

Returns:
- **result** (`Promise<PreflightReport>`): What the pre-flight found.
  - (Its fields: above, under Model › preflight › result.)

Example:
```ts
import { Model } from "spinoml/models";

const preflightReport = await Model.preflight("churned", "customers.csv", { model: "gradient_boosting_classifier" });
console.log(preflightReport.ok, preflightReport.blockers);
```
