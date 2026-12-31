# Train and measure

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## How a model is measured

`model.train(target, data, options)` trains a model, measures it on rows it has not seen, and returns a `TrainingResult`. This page explains how the measure works, and what the result holds. Every option is described in Model.train (in this file).

### Ways to measure a model

By default, 20 % of the rows, chosen at random, are kept to measure the model. **protocol** chooses another way:

| `protocol.kind` | What it does | When to use it |
|---|---|---|
| `"holdout"` (default) | One training part, one test part. **test** is the share of the test part (0.2) | Quick. The score depends on which rows fall in the test part |
| `"train_val_test"` | Also a validation part (**validation**) | To choose between models on the validation part, and keep the test part for the end |
| `"kfold"` | **nFolds** parts (5); each one is the test part once | A more reliable score, with its spread |
| `"stratified_kfold"` | The same, with the same share of each class in every part; repeated with **nRepeats** | Classification, above all with a rare class |
| `"repeated_kfold"` | k-fold, repeated **nRepeats** times (3) with other parts | Small datasets |
| `"group_kfold"` | The rows of one group (**groupColumn**) stay together | Several rows per patient, customer, machine… |
| `"temporal"` | Trains on the earliest rows, tests on the latest (**timeColumn**) | Data in time, when the model will predict the future |
| `"time_series_cv"` | The same, several times | Data in time, with a more reliable score |
| `"none"` | No measure: trains on every row | The model is already chosen. The scores are on the training rows, and too optimistic |

```ts
import { Dataset, GradientBoostingRegressor } from "spinoml";

const dataset = await Dataset.load("houses.csv");
const result = await new GradientBoostingRegressor().train("price", dataset, {
  protocol: { kind: "kfold", nFolds: 5 },
  seed: 42,
});
console.log(result.summary.test);
```

**validationData** measures the model on a separate dataset instead. Give it as it is, like the training data: it is prepared by the same steps, with the values learned on the training rows. **seed** fixes the split. A model that draws random numbers, such as a random forest, has its own **seed** among its parameters. The same seeds, data and settings give the same result on any machine.

> [!TIP]
> Keep a test dataset apart until the end, and predict it once the model is chosen: it gives the final score. Give it to **predict** as it is, not prepared. Scores used to choose a model are slightly optimistic.

### The final model

The scores come from the measure above. The model you get in `result.model` is then trained on all the training rows.

### What the result holds

- `result.summary`: each metric for each part (`test`, `train`, `validation`): its mean, its spread, its smallest and largest values over the fits. A clustering has no test: its metrics are in `result.summary.train`, computed on the prepared columns.
- `result.baselineSummary`: the same for a model that learns nothing, which always answers the mean or the most frequent class. A model worth keeping does better.
- `result.splits`: each fit, with its own metrics, their confidence intervals and its warnings.
- `result.outputs`: the predictions on the rows the model has not seen.
- `result.introspection`: what the model learned, such as its coefficients or the importance of each feature.
- `result.warnings`: read them. They say when a model has not converged, when the same rows are in the training and test parts, when a feature is made from the target, when rows without a target were left out, or when a step such as `lag` reads rows that are not in the order of time.

**saveReport** writes everything as a page (HTML) or a text (Markdown), and `Chart.create("roc", { result })` draws it. Every metric is explained in [Metrics](llms/models/metrics.md).

### Searching the best settings

`model.search` trains the model with several values of its settings, scores each candidate the way you chose above, and trains the best one again:

```ts
import { DataScript, Dataset, RandomForestClassifier } from "spinoml";

const dataset = await Dataset.load("customers.csv");
const script = await DataScript.load("customers_script.json");
const searchResult = await new RandomForestClassifier().search("churned", dataset, {
  script,
  spaces: { nEstimators: [100, 300], maxDepth: [4, 8, null] },
  protocol: { kind: "stratified_kfold", nFolds: 5 },
});
console.log(searchResult.bestParams, searchResult.bestScore);
```

Without a target, a search also chooses the number of groups of a clustering. The candidates are compared by their silhouette, from -1 to 1, where higher is better:

```ts
import { DataScript, Dataset, KMeans } from "spinoml";

const dataset = await Dataset.load("customers.csv");
const script = new DataScript("Scale").add("scale_standard", { columns: ["age", "income"] });
const searchResult = await new KMeans().search(null, dataset, {
  script,
  features: { include: ["age", "income"] },
  spaces: { nClusters: [2, 3, 4, 5, 6, 7, 8] },
});
console.log(searchResult.bestParams, searchResult.bestScore);
```

### Pause and resume

The neural network (`MLP`) trained in epochs can pause. It stops at the end of an epoch and keeps its exact state: weights, optimizer, random generator. It then continues exactly where it stopped, and gives the same model as a training without a pause.

- `trainingRun.pause()` and `trainingRun.resume()` in the same process;
- `checkpoint: { everyEpochs: 10, directory: "checkpoints" }` writes a file every 10 epochs, and `resumeFrom: "checkpoints/…json"` continues from it later, even in another process;
- `trainingRun.checkpointJSON()` gives the same state as an object, to keep it in a database.

The training that continues must have the same model, data, target and options. Otherwise, it throws `CheckpointMismatchError`.

## Model › train

Starts the training at once, on a worker thread, and returns a `TrainingRun`: await it for the `TrainingResult`, listen to its progress, pause (the MLP), resume or cancel it. By default, 20 % of the rows are kept to measure the model; see How a model is measured (in this file).

Every column except the target and the columns whose role is not `feature` is a feature, unless **features** says otherwise. A **script** is refitted inside every training part, so the evaluation stays unbiased. Problems that stop the training throw `OptionError`; a dataset that needs fixing throws `DatasetNeedsFixingError`.

Signature:
```ts
train(target: string | number | null | undefined, data: string | Dataset, options?: TrainOptions & TrainLifecycleOptions): TrainingRun;
```

Parameters:
- **target** (`string | number | null | undefined`; required): The column to predict. A column name or 0-based index. `null`: no target (the unsupervised algorithms: clustering, anomaly detection). A target given to them is not shown to the model: it is only compared with what the model found (metrics `ari` and `anomaly_roc_auc`). `undefined`: the training configuration's target, else the dataset's target role.
- **data** (`string | Dataset`; required): The training data: a Dataset, or a file's path.
- **options** (`TrainOptions & TrainLifecycleOptions`; optional, default `{}`): The evaluation, the features, the seed, a preprocessing script, checkpoints….
  - **task** (`"auto" | "regression" | "classification"`; optional, default `"auto"`): What the target holds. A column of whole numbers can hold a quantity or a class. A regressor or a classifier decides by itself; only `MLP` needs the choice.
    - `"auto"`: Decided by the type of the target and by the model.
    - `"regression"`: Quantities.
    - `"classification"`: Classes.
  - **features** (`{ include: Array<string | number> } | { exclude: Array<string | number> }`; optional, default every column with the role `"feature"`): The columns the model learns from.
    - **include** (`Array<string | number>`; optional): Only these columns: names, or numbers from 0.
    - **exclude** (`Array<string | number>`; optional): Every feature but these. Give **include** or **exclude**, not both.
  - **validationData** (`string | Dataset`; optional): Measure the model on this dataset instead of splitting. A `Dataset`, or the path of a file, with the columns of the training data. Give it as it was imported: it is prepared by the steps of the training, with the values learned on the training data. Data that look already prepared are refused.
  - **protocol** (`ProtocolOptions`; optional, default 20 % of the rows, or `"none"` without a target): How the model is measured.
    - **kind** (`ProtocolKind`; optional, default `"holdout"`): The way to measure the model. How a model is measured (in this file) says when to choose each. An option that the chosen kind does not read is refused.
      - `"holdout"`: One training part, one test part. Reads **test**, **stratify**, **shuffle**.
      - `"train_val_test"`: Also a validation part. Reads **validation**, **test**, **stratify**, **shuffle**.
      - `"kfold"`: **nFolds** parts, and each one is the test part once. Reads **nFolds**, **shuffle**, **refit**.
      - `"repeated_kfold"`: The same, **nRepeats** times with other parts. Reads **nFolds**, **nRepeats**, **refit**.
      - `"stratified_kfold"`: As `"kfold"`, with the same share of each class in every part. Reads **nFolds**, **nRepeats**, **shuffle**, **refit**.
      - `"group_kfold"`: As `"kfold"`, and the rows of a group stay together. Reads **nFolds**, **groupColumn**, **shuffle**, **refit**.
      - `"temporal"`: Trains on the earliest rows, tests on the latest. Reads **test**, **timeColumn**.
      - `"time_series_cv"`: The same, **nFolds** times. Reads **nFolds**, **timeColumn**, **refit**.
      - `"none"`: No measure: the model learns from every row, and its scores are too optimistic. The default without a target.
    - **test** (`number`; optional, default `0.2`): The share of the rows in the test part. Between 0 and 1, both excluded.
    - **validation** (`number`; optional, default `0.15`): The share of the rows in the validation part, for `"train_val_test"`. Between 0 and 1, both excluded.
    - **nFolds** (`number`; optional, default `5`): The number of parts of a cross-validation. A whole number ≥ 2.
    - **nRepeats** (`number`; optional, default 3 for `"repeated_kfold"`, 1 for `"stratified_kfold"`): How many times the cross-validation is repeated, with other parts. A whole number ≥ 1.
    - **stratify** (`boolean`; optional, default `true`): Keep the same share of each class in every part. Only for a classification.
    - **shuffle** (`boolean`; optional, default `true`): Put the rows in a random order before the split.
    - **groupColumn** (`string`; optional, default the column with the role `"group"`): The column that says which rows belong together, for `"group_kfold"`.
    - **timeColumn** (`string`; optional, default the column with the role `"time"`): The column that gives the order in time, for `"temporal"` and `"time_series_cv"`.
    - **refit** (`boolean`; optional, default `true`): After a cross-validation, train the final model on every row.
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
    - **stage** (`string`): What the training does now.
      - `"pipeline"`: A step of the preparation.
      - `"model"`: Inside one training of the model: trees, stages or epochs.
      - `"fit"`: The trainings of the model: **done** counts those that are finished. A cross-validation has several.
      - `"refit"`: The final model is trained on every row.
      - `"search"`: A candidate of a search is finished.
      - `"done"`: Everything is finished.
    - **done** (`number`): How much of this stage is done. Each stage counts for itself: in a cross-validation, `model` starts again at each training.
    - **total** (`number`): How much this stage has to do: `100 * done / total` is its percentage.
    - **label** (`string | undefined`): A detail to show, such as the name of the step.
  - **checkpoint** (`CheckpointOptions`; optional): Write the state of the training to files. Only for an `MLP` trained in epochs.
    - **everyEpochs** (`number`; optional, default `0`): Write a file every this many epochs. 0: only when the training is paused.
    - **directory** (`string`; optional): The folder of the files. It is made when it does not exist.
    - **fileName** (`string`; optional, default `<label>_fit<k>_epoch<e>_checkpoint.json`): One name for every file: each one then replaces the last.
  - **resumeFrom** (`string | object`; optional): Continue a training from its file, or from its object. The model, the data, the target and the options must be the same: otherwise, `CheckpointMismatchError`.

Returns:
- **result** (`TrainingRun`): The training in progress: await it for the TrainingResult (see [TrainingRun](llms/models/run.md)).

Example:
```ts
import { LogisticRegression } from "spinoml/models";
import { Dataset } from "spinoml/data";

const trainingDataset = await Dataset.load("customers.csv");
const features = { include: ["age", "visits", "purchases"] };
const model = new LogisticRegression({ C: 0.5 });
const trainingRun = model.train("churned", trainingDataset, { features, protocol: { kind: "stratified_kfold", nFolds: 5 }, seed: 42 });
trainingRun.on("progress", (progress: { done: number; total: number }) => console.log(progress.done, progress.total));
const result = await trainingRun;
console.log(result.summary);
```
