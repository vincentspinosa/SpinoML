# TrainingResult

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## TrainingResult

```ts
import { TrainingResult } from "spinoml/models";
```

A `TrainingResult` is a finished training: the metrics of every evaluated set (**summary**, **splits**), the baselines' metrics, the held-out predictions (**outputs**), the loss history, diagnostics and warnings, and the trained model (**model**, a `TrainedModel`).

Its save methods write its files: the outputs (which the model charts read), the metrics, the report, the predictions and the training configuration. `TrainingResult.fromFiles` reads them back. Each file is also available without a file, as text or as an object: see toJSON and the other formats (in this file).

Example:
```ts
import { LogisticRegression } from "spinoml/models";

const features = { include: ["age", "visits", "purchases"] };
const result = await new LogisticRegression().train("churned", "customers.csv", { features });
console.log(result.task, result.summary);
await result.saveReport("churn_report.html");
await result.model.save("churn_model.json");
```

## TrainingResult › Instantiate

```ts
import { TrainingResult } from "spinoml/models";
```

A TrainingResult is what awaiting `model.train(...)` gives (its constructor is used by `train`, not by you). From files, use `TrainingResult.fromFiles`.

Properties and methods:
- **model** (`TrainedModel`): The trained model (see [TrainedModel](llms/models/predict.md)).
- **algorithmId** (`string`): The algorithm.
- **task** (`string`): The task.
  - `"regression"`: The target is a quantity.
  - `"binary"`: The target has two classes.
  - `"multiclass"`: The target has three classes or more.
  - `"clustering"`: No target: the model makes groups of rows.
  - `"anomaly"`: No target: the model finds unusual rows.
- **target** (`string | null`): The target column.
- **features** (`string[]`): The feature columns.
- **labels** (`string[] | null`): Classification: the class labels (yTrue and predictions hold their indexes).
- **protocol** (`Record<string, unknown>`): How the model was measured: the options of **protocol** in `train`.
  - (Its fields: in llms/models/train.md, under Model › train › options › protocol.)
- **summary** (`Record<string, Record<string, MetricSummary>>`): The metrics of each part, by the name of the part and the id of the metric: `result.summary.test.accuracy.mean`. The parts: `test`, `validation` (when there is one) and `train`. [Metrics](llms/models/metrics.md) gives the ids.
  - **mean** (`number | null`): The mean over the fits. With a single fit, the value itself.
  - **std** (`number | null`): The standard deviation over the fits; null with a single fit.
  - **min** (`number | null`): The smallest value.
  - **max** (`number | null`): The largest value.
  - **n** (`number`): The number of fits.
- **baselineSummary** (`Record<string, Record<string, MetricSummary>>`): The same for a model that learns nothing.
  - (Its fields: above, under TrainingResult › Instantiate › summary.)
- **splits** (`object[]`): Each training of the model: one, or one for each part of a cross-validation.
  - **repeat** (`number`): Which repeat of the cross-validation, from 0.
  - **fold** (`number`): Which part of the cross-validation, from 0.
  - **nTrain** (`number`): The training rows.
  - **trainMetrics** (`Record<string, unknown>`): The metrics on the training rows, by id.
  - **evals** (`EvalSetView[]`): Each part measured.
    - **name** (`string`): The part: `test`, `validation` or `train`.
    - **rowIndexes** (`number[]`): Its rows in the data, from 0.
    - **yTrue** (`number[]`): The true values. For classes, their position in **labels**.
    - **predictions** (`number[]`): The predictions, written the same way.
    - **proba** (`number[][] | null`): Classification: the probability of each class, for each row.
    - **decision** (`number[] | null`): The decision scores, for the models that have them.
    - **scores** (`number[] | null`): Isolation forest: the anomaly scores.
    - **metrics** (`Record<string, unknown>`): Its metrics, by id: a number, or null when it can't be computed.
    - **baselineMetrics** (`Record<string, unknown>`): The metrics of a model that learns nothing.
  - **converged** (`boolean | null`): Whether the model converged; null for a model that does not iterate.
  - **nIter** (`number | null`): Its iterations.
  - **warnings** (`string[]`): Its warnings.
  - **fitMs** (`number`): Its time in milliseconds.
- **outputs** (`TrainingOutputSet[]`): The predictions on the rows the model has not seen, for each part.
  - **name** (`string`): The part: `test`, `validation` or `train`.
  - **rowIndexes** (`number[]`): Its rows in the data, from 0.
  - **yTrue** (`number[]`): The true values. For classes, their position in **labels**.
  - **predictions** (`number[]`): The predictions, written the same way.
  - **proba** (`number[][] | null`): Classification: the probability of each class, for each row.
  - **decision** (`number[] | null`): The decision scores, for the models that have them.
- **history** (`object | null`): The loss of each epoch of a neural network; null for the others.
  - **loss** (`number[]`): One value for each epoch.
- **converged** (`boolean | null`): Whether the final fit converged.
- **nTrainRows** (`number`): Rows of the final fit.
- **introspection** (`object | null`): What the model learned: coefficients, importances, centres…. Its fields depend on the model: they are on the page of its class, under “What it learns”. null for a `DummyRegressor` or a `DummyClassifier`.
- **diagnostics** (`object | null`): For a clustering: the silhouette of each row; null for the others.
  - **rowIds** (`string[]`): The identifiers of the rows.
  - **silhouette** (`object | undefined`): How well each row fits in its cluster.
    - **labels** (`number[]`): The cluster of each row.
    - **values** (`number[]`): Its silhouette, −1 to 1: near 1, it is well inside; below 0, another cluster is closer.
- **trainingProfile** (`object | null`): What is kept of the training data to recognise unusual rows.
  - **featureNames** (`string[]`): The columns the model reads.
  - **min, max, mean** (`number[]`): The range and the mean of each.
  - **nRows** (`number`): The number of rows.
  - **chol** (`number[]`): The Cholesky factor of their covariance, row by row: it gives the Mahalanobis distance.
  - **ridge** (`number`): What was added to the covariance to keep it stable.
  - **referenceD2** (`number[]`): The squared distances of the training rows, in order (2,001 at most).
- **permutationImportance** (`object | null`): How much the score drops when a column is shuffled; null when it was not asked.
  - **evalSet** (`string`): The part it was measured on.
  - **scoring** (`string`): The score used.
  - **nRepeats** (`number`): How many times each column was shuffled.
  - **features** (`string[]`): The columns.
  - **mean** (`number[]`): For each column, the mean drop of the score. Near 0: the model does not need it.
  - **stdAcrossSplits** (`number[] | null`): Its standard deviation over the trainings; null with a single one.
  - **perSplit** (`object[]`): The detail of each training.
    - **repeat, fold** (`number`): Which one.
    - **baseline** (`number`): The score before any shuffle.
    - **mean, std** (`number[]`): The drop for each column.
- **warnings** (`string[]`): The engine's warnings.
- **explorationFit** (`boolean`): The training data was made by steps that learned from all its rows.
- **preprocessing** (`object`): The preparation kept in the model.
  - **steps** (`number`): The number of steps.
  - **unknownReason** (`string | null`): Why it can't be kept, for example steps that ran before a join: new rows must then go through the same steps, with the values learned on the training data.
- `static fromFiles(files): Promise<TrainingFiles>`: Read a training back from its files.
- `saveOutputs(file: string): Promise<string>`: Write the held-out predictions.
- `saveMetrics(file, options?): Promise<string>`: Write the metrics.
- `saveReport(file, options?): Promise<string>`: Write the report.
- `savePredictionsCsv(file: string): Promise<string>`: Write the predictions as CSV.
- `toDataset(): Promise<Dataset>`: The data with the predictions as new columns.
- `toJSON(): TrainingResultJson`: The result as plain JSON, without the model (NaN and infinite numbers become null).
- `toHtml(): Promise<string>`: The report as an HTML page: what **saveReport** writes.
- `toMarkdown(): Promise<string>`: The report in Markdown: what **saveReport** writes in a .md file.
- `toMetricsJson(): string`: The metrics file's JSON text: what **saveMetrics** writes.
- `toMetricsCsv(): string`: The metrics as a CSV text: what **saveMetrics** writes in a .csv file.
- `toOutputsJson(): string`: The outputs file's text: what **saveOutputs** writes.
- `toPredictionsCsv(): string`: The held-out predictions as a CSV text: what **savePredictionsCsv** writes.
- `toTrainingConfig(): Record<string, unknown>`: The training configuration's object: give it as **config** to train the same way again. The settings of the model are not in it (see `model.toConfig`).
- `saveTrainingConfig(file: string): Promise<string>`: Write the training configuration.

Example:
```ts
import { LogisticRegression } from "spinoml/models";

const features = { include: ["age", "visits", "purchases"] };
const result = await new LogisticRegression().train("churned", "customers.csv", { features });
console.log(result.features, result.labels, result.splits.length);
```

## TrainingResult › fromFiles

Reads the files a training wrote (metrics, outputs, model): the summaries, the splits' metrics, the warnings, the outputs and the model. What only a training in this process has (introspection, diagnostics, history) is null.

Signature:
```ts
static fromFiles(files: TrainingFilesInput): Promise<TrainingFiles>;
```

Parameters:
- **files** (`TrainingFilesInput`; required): The files (at least one).
  - **metrics** (`string | object`; optional): A metrics report (`spinoml-metrics-report`): its path, object or bytes.
  - **outputs** (`string | object`; optional): A model outputs file (`spinoml-model-outputs`): its path, object or bytes.
  - **model** (`string | object`; optional): The model file (`spinoml-model`): its path, object or bytes.
  - **data** (`Dataset`; optional): The training data, to give the outputs' rows their 0-based indexes.

Returns:
- **result** (`Promise<TrainingFiles>`): The training as the files hold it.
  - **algorithmId** (`string`): The algorithm.
  - **task** (`string | null`): The task.
    - `"regression"`: The target is a quantity.
    - `"binary"`: The target has two classes.
    - `"multiclass"`: The target has three classes or more.
    - `"clustering"`: No target: the model makes groups of rows.
    - `"anomaly"`: No target: the model finds unusual rows.
  - **target** (`string | null`): The target.
  - **labels** (`string[] | null`): The classes.
  - **protocol** (`Record<string, unknown> | null`): How the model was measured.
  - **summary, baselineSummary** (`Record<string, Record<string, MetricSummary>> | null`): The metrics of each part.
    - (Its fields: above, under TrainingResult › Instantiate › summary.)
  - **splits** (`object[]`): Each training of the model: **repeat**, **fold**, **nTrain**, **trainMetrics**, **evals**, **converged**, **nIter** and **warnings**.
  - **outputs** (`UploadedOutputSet[] | null`): The predictions of each part.
    - **name** (`string`): The part: `test`, `validation` or `train`.
    - **rowIds** (`string[]`): The identifiers of its rows.
    - **rowIndexes** (`Array<number | null> | null`): Its rows in **data**, from 0; null without **data**.
    - **yTrue** (`number[]`): The true values. For classes, their position in **labels**.
    - **predictions** (`number[]`): The predictions, written the same way.
    - **proba** (`number[][] | null`): Classification: the probability of each class, for each row.
    - **decision** (`number[] | null`): The decision scores, for the models that have them.
  - **model** (`TrainedModel | null`): The model.
  - **datasetFingerprint** (`string | null`): The training data's fingerprint.
  - `saveOutputs(file: string): Promise<string>`: Write the outputs file again.
  - `saveMetrics(file: string, options?: { format?: "json" | "csv" }): Promise<string>`: Write the metrics again (JSON or CSV).

Example:
```ts
import { TrainingResult } from "spinoml/models";

const trainingFiles = await TrainingResult.fromFiles({ metrics: "churn_metrics.json", outputs: "churn_outputs.json", model: "churn_model.json" });
console.log(trainingFiles.summary, trainingFiles.model?.featureNames);
```

## TrainingResult › saveOutputs

Writes the held-out predictions (`spinoml-model-outputs`): `Chart.create` reads it (**outputsFile**).

Signature:
```ts
saveOutputs(file: string): Promise<string>;
```

Parameters:
- **file** (`string`; required): The path to write.

Returns:
- **result** (`Promise<string>`): The path written.

Example:
```ts
import { LogisticRegression } from "spinoml/models";

const features = { include: ["age", "visits", "purchases"] };
const result = await new LogisticRegression().train("churned", "customers.csv", { features });
const writtenPath = await result.saveOutputs("churn_outputs.json");
console.log(writtenPath);
```

## TrainingResult › saveMetrics

Writes the metrics: JSON (`spinoml-metrics-report`, the default) or CSV (from `format`, else the file's extension).

Signature:
```ts
saveMetrics(file: string, options?: { format?: "json" | "csv" }): Promise<string>;
```

Parameters:
- **file** (`string`; required): The path to write.
- **options** (`{ format?: "json" | "csv" }`; optional, default `{}`): The format.
  - **format** (`"json" | "csv"`; optional, default from the extension, else json): The format of the file.
    - `"json"`: `TrainingResult.fromFiles` reads it.
    - `"csv"`: For a spreadsheet.

Returns:
- **result** (`Promise<string>`): The path written.

Example:
```ts
import { LogisticRegression } from "spinoml/models";

const features = { include: ["age", "visits", "purchases"] };
const result = await new LogisticRegression().train("churned", "customers.csv", { features });
const writtenPath = await result.saveMetrics("churn_metrics.json");
console.log(writtenPath);
```

## TrainingResult › saveReport

Writes the training report: HTML (the default) or Markdown (from `format`, else the extension).

Signature:
```ts
saveReport(file: string, options?: { format?: "html" | "md" }): Promise<string>;
```

Parameters:
- **file** (`string`; required): The path to write.
- **options** (`{ format?: "html" | "md" }`; optional, default `{}`): The format.
  - **format** (`"html" | "md"`; optional, default from the extension, else html): The format of the file.
    - `"html"`: A page, with charts.
    - `"md"`: A text, in Markdown.

Returns:
- **result** (`Promise<string>`): The path written.

Example:
```ts
import { LogisticRegression } from "spinoml/models";

const features = { include: ["age", "visits", "purchases"] };
const result = await new LogisticRegression().train("churned", "customers.csv", { features });
const writtenPath = await result.saveReport("churn_report.html");
console.log(writtenPath);
```

## TrainingResult › savePredictionsCsv

Writes the held-out predictions as CSV (out-of-fold for a cross-validation).

Signature:
```ts
savePredictionsCsv(file: string): Promise<string>;
```

Parameters:
- **file** (`string`; required): The path to write.

Returns:
- **result** (`Promise<string>`): The path written.

Example:
```ts
import { LogisticRegression } from "spinoml/models";

const features = { include: ["age", "visits", "purchases"] };
const result = await new LogisticRegression().train("churned", "customers.csv", { features });
const writtenPath = await result.savePredictionsCsv("churn_predictions.csv");
console.log(writtenPath);
```

## TrainingResult › toDataset

Gives a new `Dataset`. With a target, it holds the held-out rows only (never rows the model learned from), with `predicted_<target>` and one probability column per class. Without a target, it holds every row, with its `cluster`, or its `anomaly` label and `anomaly_score`. The column `prediction_set` says where each row comes from. The new columns have the role `"exclude"`, so no model takes them as features.

Signature:
```ts
toDataset(): Promise<Dataset>;
```

Returns:
- **result** (`Promise<Dataset>`): The rows with their predictions.

Example:
```ts
import { LogisticRegression } from "spinoml/models";

const features = { include: ["age", "visits", "purchases"] };
const result = await new LogisticRegression().train("churned", "customers.csv", { features });
const scoredDataset = await result.toDataset();
await scoredDataset.toCsv("churn_scored.csv");
```

## TrainingResult › toJSON and the other formats

**toJSON** gives the metrics, splits, outputs, history and diagnostics as plain JSON, to store them or send them to a page. It does not hold the model: that is `result.model.toJSON()`.

The other methods below give what the save methods write, as text or as an object, so an application can answer a request or fill a database without writing a file.

Signature:
```ts
toJSON(): TrainingResultJson;
toHtml(): Promise<string>;
toMarkdown(): Promise<string>;
toMetricsJson(): string;
toMetricsCsv(): string;
toOutputsJson(): string;
toPredictionsCsv(): string;
toTrainingConfig(): Record<string, unknown>;
```

Returns:
- **result** (`TrainingResultJson`): The fields of the result, as plain JSON.
  - **formatVersion** (`string`): The version of this description.
  - **algorithmId** (`string`): The algorithm.
  - **task** (`string`): The task.
    - `"regression"`: The target is a quantity.
    - `"binary"`: The target has two classes.
    - `"multiclass"`: The target has three classes or more.
    - `"clustering"`: No target: the model makes groups of rows.
    - `"anomaly"`: No target: the model finds unusual rows.
  - **target** (`string | null`): The target column.
  - **features** (`string[]`): The feature columns.
  - **labels** (`string[] | null`): Classification: the class labels (yTrue and predictions hold their indexes).
  - **protocol** (`Record<string, unknown>`): How the model was measured: the options of **protocol** in `train`.
    - (Its fields: in llms/models/train.md, under Model › train › options › protocol.)
  - **summary** (`Record<string, Record<string, MetricSummary>>`): The metrics of each part, by the name of the part and the id of the metric: `result.summary.test.accuracy.mean`. The parts: `test`, `validation` (when there is one) and `train`. [Metrics](llms/models/metrics.md) gives the ids.
    - (Its fields: above, under TrainingResult › Instantiate › summary.)
  - **baselineSummary** (`Record<string, Record<string, MetricSummary>>`): The same for a model that learns nothing.
    - (Its fields: above, under TrainingResult › Instantiate › summary.)
  - **splits** (`object[]`): Each training of the model: one, or one for each part of a cross-validation.
    - (Its fields: above, under TrainingResult › Instantiate › splits.)
  - **outputs** (`TrainingOutputSet[]`): The predictions on the rows the model has not seen, for each part.
    - (Its fields: above, under TrainingResult › Instantiate › outputs.)
  - **history** (`object | null`): The loss of each epoch of a neural network; null for the others.
    - **loss** (`number[]`): One value for each epoch.
  - **converged** (`boolean | null`): Whether the final fit converged.
  - **nTrainRows** (`number`): Rows of the final fit.
  - **introspection** (`object | null`): What the model learned: coefficients, importances, centres…. Its fields depend on the model: they are on the page of its class, under “What it learns”. null for a `DummyRegressor` or a `DummyClassifier`.
  - **diagnostics** (`object | null`): For a clustering: the silhouette of each row; null for the others.
    - **rowIds** (`string[]`): The identifiers of the rows.
    - **silhouette** (`object | undefined`): How well each row fits in its cluster.
      - **labels** (`number[]`): The cluster of each row.
      - **values** (`number[]`): Its silhouette, −1 to 1: near 1, it is well inside; below 0, another cluster is closer.
  - **permutationImportance** (`object | null`): How much the score drops when a column is shuffled; null when it was not asked.
    - (Its fields: above, under TrainingResult › Instantiate › permutationImportance.)
  - **warnings** (`string[]`): The engine's warnings.
  - **explorationFit** (`boolean`): The training data was made by steps that learned from all its rows.
  - **preprocessing** (`object`): The preparation kept in the model.
    - **steps** (`number`): The number of steps.
    - **unknownReason** (`string | null`): Why it can't be kept, for example steps that ran before a join: new rows must then go through the same steps, with the values learned on the training data.

### The other formats

- `toHtml(): Promise<string>`: The report as an HTML page: what **saveReport** writes.
- `toMarkdown(): Promise<string>`: The report in Markdown: what **saveReport** writes in a .md file.
- `toMetricsJson(): string`: The metrics file's JSON text: what **saveMetrics** writes.
- `toMetricsCsv(): string`: The metrics as a CSV text: what **saveMetrics** writes in a .csv file.
- `toOutputsJson(): string`: The outputs file's text: what **saveOutputs** writes.
- `toPredictionsCsv(): string`: The held-out predictions as a CSV text: what **savePredictionsCsv** writes.
- `toTrainingConfig(): Record<string, unknown>`: The training configuration's object: give it as **config** to train the same way again. The settings of the model are not in it (see `model.toConfig`).

Example:
```ts
import { LogisticRegression } from "spinoml/models";

const features = { include: ["age", "visits", "purchases"] };
const result = await new LogisticRegression().train("churned", "customers.csv", { features });
const resultJson = result.toJSON();
console.log(resultJson.summary, resultJson.features);
const reportPage = await result.toHtml();
console.log(reportPage.length, result.toMetricsCsv());
```

## TrainingResult › saveTrainingConfig

Writes a `spinoml-training-config` file: `train(..., { config })` applies it. It holds the target, the features, the roles, the script, the measure and the seed, with the columns by name. The settings of the model are written by `model.saveConfig`.

Signature:
```ts
saveTrainingConfig(file: string): Promise<string>;
```

Parameters:
- **file** (`string`; required): The path to write.

Returns:
- **result** (`Promise<string>`): The path written.

Example:
```ts
import { LogisticRegression } from "spinoml/models";

const features = { include: ["age", "visits", "purchases"] };
const result = await new LogisticRegression().train("churned", "customers.csv", { features });
const writtenPath = await result.saveTrainingConfig("churn_training_config.json");
console.log(writtenPath);
```
