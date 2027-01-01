# Predict

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## How predictions work

`trainedModel.predict(data)` predicts new rows. **data** is one row or several, as plain objects, a `Dataset`, or the path of a CSV file. This page explains what happens before and after the computation.

### Give new data as they are

> [!IMPORTANT]
> One rule is enough: give new data as they are, before any preparation. The model prepares them itself.

A model keeps every step that its training data went through, with the values they learned: means, medians, categories, limits. These are the steps of the script given to **train**, and those that you ran on the dataset before. **predict** applies them to the new rows, with those values and not new ones. A new row goes through exactly what the training rows went through, whether it comes alone or with a million others.

```ts
import { DataScript, Dataset, GradientBoostingRegressor } from "spinoml";

const customers = await Dataset.load("customers.csv");
const script = new DataScript("Prepare")
  .add("scale_standard", { columns: ["age", "income"] })
  .add("one_hot", { columns: ["city"] });
const { model } = await new GradientBoostingRegressor().train("spending", customers, {
  script,
  features: { include: ["age", "income", "city"] },
});

// The age in years, the income as it is, the name of the city: nothing to scale, nothing to encode.
const output = await model.predict({ age: 42, income: 38000, city: "Paris" });
console.log(output.predictions[0]);
```

| What you have | What to give |
|---|---|
| New rows: the objects of a request or of a database, a CSV file, a `Dataset` | These rows, as they are |
| The test part that your script made, next to the training part | This part, as it is. SpinoML knows it, and does not prepare it twice |
| Rows that you prepared yourself | The same rows, before your preparation. The prepared ones are refused |
| A file that the steps of the model prepared, with the values of the training | The file, with `dataState: "preprocessed"` |
| A new file with the errors that `fixData` repaired in the training file | The file, repaired by the same **steps**: see [fixData](llms/data/fix-data.md). Repairing a file is not preparing it |

> [!WARNING]
> Do not run your script on the new rows. A script holds the steps, not the values that they learned: run on three new customers, it would use the mean of these three customers instead of the mean of the training, and the predictions would be wrong.

The path of a file is the simplest choice for a file: it is read as the training file was, with its decimal comma, its dates, its marks for missing values and its types (a class written `1`, `2`, `3` that was a category stays one). A `Dataset` keeps the options it was loaded with. When they give other values than those of the training file would, **predict** refuses it, and says which options to give.

### The check of the columns

The columns the model reads must be present, with a type it can use. Otherwise, **predict** throws `SchemaMismatchError`, whose message names the column. The same happens when a value is missing and no step of the model fills it. When a step fills it, a column that no row has is read as missing, and **warnings** of the output says so. Other columns are ignored.

The numbers must also mean the same thing. A column written in kg in the training data and in lb in the new file is refused. A unit that only one of the two files has, or hours without their time zone, are read as they are, and **warnings** of the output says so.

A category that the training never saw, or a missing one when none was missing in the training, throws `PreprocessingStateError`, unless the script accepts it: see [New categories](llms/data/scripts.md).

`trainedModel.inputSchema()` lists the columns to give: see [Validate the input](llms/integrate/validation.md).

### No step is applied twice

SpinoML knows what was done to a dataset in the same program, and to the objects that its `rows()` gives:

- the rows are as they were imported: the model prepares them;
- they come from the run that made the training data, as its test part does, or they went through the first steps of the model only: the model applies the steps that are left;
- they went through a script of their own: `PreprocessingStateError`. Give the rows as they were imported.

For a file, or for objects that come from elsewhere, it looks at the data. A column that only the preparation makes (`city_Paris`), a number where the training had a text, an age of `-0.53` where the training had `18` to `78`: the rows look already prepared, and nothing says with which values. **predict** throws `PreprocessingStateError`, and says what it saw. When there is only a doubt, it predicts, and **warnings** says what to check.

No check can see everything: `0.4` can be a real rate, or an age already scaled. So the rule does not change: give the rows as they are.

**dataState** answers when an error asks: `"raw"` for rows that are not prepared, `"preprocessed"` for rows that went through the steps of the model, with the values of the training.

A table made by joining datasets, by stacking them or by grouping rows is a new table: the new rows have its columns, and the model keeps the steps that come after it. The steps done before are lost: **warnings** of the training says so, and **predict** refuses rows that were not prepared like the training data. Put the datasets together first, and give the other steps to **train**: see [Several datasets](llms/data/scripts.md).

### Classes and probabilities

For a classification, **predictions** holds the classes, and **proba** the probability of each class, in the order of **classLabels**. With two classes, the positive class (**positiveClass**) is predicted when its probability is above 0.5 (at 0.5 exactly, the model decides). **threshold** changes this limit: the positive class is then predicted from this probability, included. A lower one finds more positive cases, and gives more false alarms. The metrics and the confusion matrix follow it.

A column of `yes` and `no` is read as true and false. For such a target, **predictions** holds `true` and `false`, not your words, and **positiveClass** is `"true"`. **classLabels** always holds texts: `["false", "true"]`. To answer with your words: `output.predictions.map((prediction) => (prediction ? "yes" : "no"))`.

### Unusual rows

A model is reliable on rows like those it learned from. **predict** flags the others in **extrapolation**: values outside the range seen in training, or rows far from the training rows as a whole (Mahalanobis distance). A prediction for a flagged row deserves caution.

```ts
import { Model } from "spinoml";

const model = await Model.load("model.json");
const output = await model.predict("new_customers.csv");
output.predictions.forEach((prediction, i) => {
  if (output.extrapolation?.flagged[i]) console.log("Unusual row:", output.rowIndexes[i], prediction, output.extrapolation.outOfRange[i]);
});
```

### Metrics on new rows

When the rows hold the column to predict, `output.metrics` compares the predictions with the true values. `metrics.status` is then `"computed"`; otherwise, it says why there are none.

The numbers of the confusion matrix are in the data of its chart: `const { labels, counts } = (await Chart.create("confusion", { output })).data`. `counts[i][j]` is the number of rows of the class `labels[i]` that were predicted as `labels[j]`.

### A row that needs those before it

A step such as `lag` or `rolling` reads the rows before each row. Give **predict** the last known rows and the new one, in order, and choose the new one: `model.predict([...lastRows, newRow], { start: -1 })`. The rows that are not chosen are read by the preparation, and get no prediction. A complete example: [Forecasting from past values](llms/data/scripts.md).

### Comparing models

`predictMany` predicts the same rows with several models, at the same time, and `compareModels` compares them:

```ts
import { Model, compareModels, predictMany } from "spinoml";

const models = [await Model.load("logistic_model.json"), await Model.load("forest_model.json")];
const outputs = await predictMany(models, "test.csv");
const comparison = await compareModels(outputs);
console.log(comparison.ranking);
console.log(comparison.pairs);
```

- **ranking** puts the models in order for each metric. Equal values share a rank.
- **pairs** tests every pair of models on the same rows. For a classification: McNemar's test on the accuracy, and DeLong's test on the ROC AUC when both models give probabilities. For a regression: the paired t-test and the Wilcoxon signed-rank test on the absolute errors.

A small p-value means that chance alone would rarely give such a difference on these rows. Models that do not predict the same target, classes or rows are not compared, and the reason is given.

`PredictionRun.of(outputs)` keeps the models, their predictions and the comparison in one file.

## TrainedModel

```ts
import { TrainedModel } from "spinoml/models";
```

A `TrainedModel` is a trained model: `result.model` after a training, `Model.load(file)`, or `Model.fromJSON(value)` from a database. It **predict**s new rows. When it holds the preprocessing that made its training data, new rows go through it first, with the values the steps learned.

**inputSchema** and **toJsonSchema** say what a row must hold, to check a request or build a form. **warmUp** makes the first prediction as fast as the next ones.

**save** writes the model file and **toJSON** gives its object.

Example:
```ts
import { Model } from "spinoml/models";

const trainedModel = await Model.load("churn_model.json");
const newCustomersPredictions = await trainedModel.predict("new_customers.csv");
console.log(newCustomersPredictions.predictions, newCustomersPredictions.metrics);
await newCustomersPredictions.saveCsv("new_customers_predictions.csv");
```

## TrainedModel › Instantiate

```ts
import { TrainedModel } from "spinoml/models";
```

Use `result.model` (after `await model.train(...)`), `Model.load(file)` or `Model.fromJSON(value)`: the constructor reads a model file's object and is meant for them.

Properties and methods:
- **algorithmId** (`string`): The algorithm.
- **params** (`Record<string, unknown>`): The model file's parameters.
- **task** (`string | null`): The task.
  - `"regression"`: The target is a quantity.
  - `"binary"`: The target has two classes.
  - `"multiclass"`: The target has three classes or more.
  - `"clustering"`: No target: the model makes groups of rows.
  - `"anomaly"`: No target: the model finds unusual rows.
- **target** (`string | null`): The target column.
- **featureNames** (`string[]`): The features, in order.
- **labels** (`string[] | null`): Classification: the class labels.
- **embeddedPreprocessing** (`boolean`): The model file carries the preprocessing that made its training data (applied to raw new data).
- **modelIdentity** (`ModelIdentity`): The file's identity.
  - **fileName** (`string | null`): The name of the model's file; null when it was never saved or loaded.
  - **modelType** (`string`): The algorithm, for example `random_forest_classifier`.
  - **modelFingerprint** (`string | null`): `sha256:` and the SHA-256 of the file: the same for the same file.
- `predict(data, rowSelection?, options?): Promise<ModelOutput>`: Predict new rows.
- `inputSchema(): Promise<ModelInputSchema>`: The columns a row must hold.
- `toJsonSchema(): Promise<Record<string, unknown>>`: The same as a standard JSON Schema.
- `warmUp(): Promise<void>`: Make the first prediction as fast as the next ones.
- `save(file: string): Promise<string>`: Write the model file.
- `toJSON(): Record<string, unknown>`: The model file's object.

Example:
```ts
import { Model } from "spinoml/models";

const trainedModel = await Model.load("churn_model.json");
console.log(trainedModel.algorithmId, trainedModel.featureNames, trainedModel.modelIdentity);
```

## TrainedModel › predict

Predicts one row or many. Give plain objects as they come from JSON, a `Dataset`, or the path of a CSV file. A file is read as the training file was: the same marks for numbers, dates and missing values. Give new rows as they are, never prepared: the preparation is saved in the model, which applies it before the prediction, with the values it learned.

When the rows hold the target, the metrics are computed too. Rows that lack a column the model reads, whose types do not match, or whose numbers are in another unit, throw `SchemaMismatchError`. Rows that went through a script of their own throw `PreprocessingStateError`. What is worth checking is in **warnings**.

See Give new data as they are (in this file) for what to give in each case, How predictions work (in this file) for the checks, the preprocessing and the unusual rows, and [Predict from JSON rows](llms/integrate/json-rows.md) for an application.

Signature:
```ts
predict(data: Row | readonly Row[] | string | Dataset, options?: PredictOptions): Promise<ModelOutput>;
predict(data: Row | readonly Row[] | string | Dataset, rowSelection: RowSelection, options?: PredictOptions): Promise<ModelOutput>;
```

Parameters:
- **data** (`Row | readonly Row[] | string | Dataset`; required): The rows: one object, an array of objects, a Dataset, or a file's path. `{ column_name: value }`, as `JSON.parse` gives them. A value is a string, a number, a bigint, a boolean, a `Date` or null. `null`, `undefined`, `NaN`, an empty string and an absent key are missing values. A key written in another way (`Income` for `income`) is refused. The columns are those of **inputSchema**; other keys are ignored.
- **rowSelection** (`RowSelection`; optional, default `null`): Which rows: all of them, a list, or a range. - `null`: every row. • A list of row numbers, from 0. A negative one counts from the end: `[0, 5, -1]`. • A range, as a slice in Python: `{ start: 0, stop: 50, step: 2 }`. A selection with no row, or with a row that doesn't exist, throws `RowSelectionError`.
  - **start** (`number | null`; optional, default `0`): The first row. A negative number counts from the end.
  - **stop** (`number | null`; optional, default the number of rows): The row after the last one. A negative number counts from the end.
  - **step** (`number | null`; optional, default `1`): One row in **step**. A negative number goes backwards, and 0 is refused.
- **options** (`PredictOptions`; optional, default `{}`): The threshold, the seed, the data's state.
  - **threshold** (`number`; optional, default the model's (0.5)): Two classes: the probability above which the positive class is predicted. Between 0 and 1. A lower one finds more positive cases, and gives more false alarms.
  - **seed** (`string | number | bigint`; optional, default `"0"`): Written in **metadata**. No prediction draws random numbers.
  - **dataState** (`"raw" | "preprocessed"`; optional): Whether the rows are already prepared. Give it only when an error asks for it. SpinoML usually finds out by itself: see No step is applied twice (in this file).
    - `"raw"`: The rows are as they were before the preparation: the model prepares them. The default for plain objects.
    - `"preprocessed"`: The rows are already prepared: the model takes them as they are.
  - **extrapolation** (`boolean`; optional, default `true`): Look for the rows unlike those the model learned from. `false` is faster, and **extrapolation** is then null in the output.
  - **metrics** (`boolean`; optional, default `true`): Compute the metrics when the rows hold the target. `false` skips them.
  - **signal** (`AbortSignal`; optional): Stops the prediction when it is aborted: it then throws `CancelledError`.

Returns:
- **result** (`Promise<ModelOutput>`): The predictions, probabilities, metrics and where they come from.
  - **predictions** (`Array<number | string | boolean>`): One prediction for each row: a number, a class, the number of a cluster, or −1 for an anomaly and 1 for a normal row.
  - **proba** (`number[][] | null`): Classification: for each row, the probability of each class, in the order of **classLabels**.
  - **classLabels** (`string[] | null`): Classification: the classes.
  - **scores** (`number[] | null`): Isolation forest: the anomaly scores (higher is more unusual). K-means: the distances to the centres.
  - **thresholdApplied** (`number | null`): Two classes: the threshold used.
  - **positiveClass** (`string | null`): Two classes: the positive class, whose probability is compared with the threshold.
  - **extrapolation** (`object | null`): The rows unlike those of the training.
    - **outOfRange** (`string[][]`): For each row, the columns whose value is outside the range seen in training.
    - **mahalanobisPercentile** (`number[]`): For each row, how far it is from the training rows as a whole: 99 means farther than 99 % of them.
    - **flagged** (`boolean[]`): For each row, whether it is unusual: treat its prediction with caution.
    - **summary** (`object`): The totals.
      - **rowsOutOfRange** (`number`): Rows with a value outside the range.
      - **rowsBeyondP99** (`number`): Rows farther than 99 % of the training rows.
      - **perFeature** (`Record<string, number>`): For each column, the rows outside its range.
  - **metrics** (`object`): The metrics, when the rows hold the true values.
    - **status** (`"computed" | "skipped" | "no_ground_truth" | "not_applicable" | "unavailable"`): Whether there are metrics.
      - `"computed"`: Yes: they are in **values**.
      - `"skipped"`: You gave `metrics: false`.
      - `"no_ground_truth"`: The rows do not hold the target.
      - `"not_applicable"`: The model has no target.
      - `"unavailable"`: They could not be computed: **reason** says why.
    - **reason** (`string | null`): Why there are none.
    - **n** (`number | null`): The number of rows measured.
    - **values** (`Record<string, MetricView> | null`): Each metric, by its id.
      - **label** (`string`): The metric's name, to show.
      - **value** (`number | null`): Its value; null when it can't be computed.
      - **direction** (`"higher" | "lower" | "none"`): Which values are better.
        - `"higher"`: A larger value is better.
        - `"lower"`: A smaller value is better.
        - `"none"`: Neither: the metric only describes.
      - **ci** (`object | null`): Its confidence interval, when there is one.
        - **low** (`number`): The lower limit.
        - **high** (`number`): The upper limit.
        - **method** (`string`): How it was computed.
          - `"wilson"`: A formula, for a share such as the accuracy.
          - `"bootstrap"`: From many random draws of the rows.
        - **level** (`number`): Its level: 0.95 is 95 %.
      - **note** (`string | null`): Why the value or its interval is missing.
  - **rowIndexes** (`number[]`): For each prediction, its row in the data, from 0.
  - **droppedRows** (`number[]`): The rows that the preparation removed: they have no prediction.
  - **modelIdentity** (`ModelIdentity`): Which model made the predictions.
    - **fileName** (`string | null`): The name of the model's file; null when it was never saved or loaded.
    - **modelType** (`string`): The algorithm, for example `random_forest_classifier`.
    - **modelFingerprint** (`string | null`): `sha256:` and the SHA-256 of the file: the same for the same file.
  - **metadata** (`object`): Where the predictions come from: data, time, versions, settings.
    - **datasetFingerprint** (`string`): The fingerprint of the data.
    - **datasetFileName** (`string | null`): The name of the data's file.
    - **datasetFileSha256** (`string | null`): The SHA-256 of that file.
    - **createdAt** (`string`): When the prediction was made (ISO 8601).
    - **spinomlVersion** (`string`): The version of the package.
    - **engineVersion** (`string`): The version of the engine.
    - **seed** (`string`): The seed given.
    - **threshold** (`number | null`): The threshold used.
    - **rowSelection** (`RowSelection`): The rows asked for.
    - **preprocessing** (`object | null`): What was done with the preparation of the model; null when it has none.
      - **mode** (`"apply" | "skip"`): Whether it was applied.
        - `"apply"`: The rows went through it.
        - `"skip"`: The rows were already prepared.
      - **why** (`string`): How it was decided.
        - `"same_run"`: The same steps prepared the rows, with the same values: those of the run that made the training data.
        - `"first_steps"`: The rows went through the first steps of the preparation only, and the others were applied.
        - `"training_data"`: They are the very data the training started from.
        - `"raw_columns"`: The rows are as they were before the preparation: their columns, or their values, say it.
        - `"dataState"`: You said it, or the rows are plain objects.
      - **columns** (`string[]`): The columns that decided it.
  - **warnings** (`string[]`): Messages to read.
  - **embeddedPreprocessing** (`boolean`): Whether the model holds a preparation.
  - `saveCsv(file: string): Promise<string>`: Write the predictions as a CSV file.
  - `saveOutputs(file: string): Promise<string>`: Write the predictions as a file that `Chart.create` reads (**outputsFile**).
  - `toCsvText(): string`: The text that **saveCsv** writes.
  - `toOutputsJson(): string`: The text that **saveOutputs** writes.
  - `toJSON(): ModelOutputJson`: The fields above as plain JSON, to send to a page. `NaN` and infinite numbers become null.
  - `toDataset(): Promise<Dataset>`: The rows with the predictions as new columns: `predicted_<target>` and the probabilities, or the cluster, or the anomaly label and score.

Example:
```ts
import { Model } from "spinoml/models";

const trainedModel = await Model.load("churn_model.json");
const onePrediction = await trainedModel.predict({ age: 42, visits: 12, purchases: 3 });
console.log(onePrediction.predictions[0], onePrediction.proba);
const filePredictions = await trainedModel.predict("new_customers.csv", { start: 0, stop: 100 }, { threshold: 0.4 });
console.log(filePredictions.predictions);
```

## TrainedModel › inputSchema

Describes the columns a prediction needs, as they are before the model's preprocessing: types, whether a value may be missing, the categories and the ranges seen in training. Use it to build a form.

Signature:
```ts
inputSchema(): Promise<ModelInputSchema>;
```

Returns:
- **result** (`Promise<ModelInputSchema>`): The description.
  - **formatVersion** (`"1.0.0"`): The version of this description.
    - `"1.0.0"`: The only version.
  - **algorithmId** (`string`): The algorithm, for example `logistic_regression`.
  - **task** (`string | null`): The task.
    - `"regression"`: The target is a quantity.
    - `"binary"`: The target has two classes.
    - `"multiclass"`: The target has three classes or more.
    - `"clustering"`: No target: the model makes groups of rows.
    - `"anomaly"`: No target: the model finds unusual rows.
  - **target** (`string | null`): The column that is predicted: a row does not need it.
  - **columns** (`InputColumn[]`): The columns that a row must hold.
    - **name** (`string`): The column's name.
    - **type** (`StoredColumnType`): Its type.
      - `"Integer"`: Whole numbers.
      - `"Float"`: Decimal numbers.
      - `"Boolean"`: true or false.
      - `"Categorical"`: Categories: a text that repeats, such as a city.
      - `"Text"`: Free text, such as a comment.
      - `"Date"`: A day: `2024-12-31`.
      - `"Datetime"`: A day and a time, to the millisecond: `2024-12-31T18:30:00`.
    - **nullable** (`boolean`): Whether the value can be missing: the preparation of the model then fills it.
    - **categories** (`string[] | null`): The values seen in training; null when it is not a category.
    - **min, max** (`number | null`): The range seen in training: a value outside is accepted, and flagged. null for a column that the preparation changes.

Example:
```ts
import { Model } from "spinoml/models";

const trainedModel = await Model.load("churn_model.json");
const inputSchema = await trainedModel.inputSchema();
for (const column of inputSchema.columns) console.log(column.name, column.type, column.nullable, column.categories);
```

## TrainedModel › toJsonSchema

Gives one row's description as a JSON Schema (draft 2020-12), which validators and form libraries read. Other keys are allowed: **predict** ignores them. See [Validate the input](llms/integrate/validation.md).

Signature:
```ts
toJsonSchema(): Promise<Record<string, unknown>>;
```

Returns:
- **result** (`Promise<Record<string, unknown>>`): The JSON Schema of one row.

Example:
```ts
import { Model } from "spinoml/models";

const trainedModel = await Model.load("churn_model.json");
const rowSchema = await trainedModel.toJsonSchema();
console.log(JSON.stringify(rowSchema, null, 2));
```

## TrainedModel › warmUp

Starts the worker threads and sends them the model. Call it once when a server starts, before it accepts requests.

Signature:
```ts
warmUp(): Promise<void>;
```

Returns:
- **result** (`Promise<void>`): Resolves when every worker thread is ready.

Example:
```ts
import { Model } from "spinoml/models";

const trainedModel = await Model.load("churn_model.json");
await trainedModel.warmUp();
console.log("ready");
```

## TrainedModel › save

Writes the `spinoml-model` file, which `Model.load` reads. `.json` is added to a name without an extension.

Signature:
```ts
save(file: string): Promise<string>;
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
const writtenPath = await result.model.save("churn_model.json");
console.log(writtenPath);
```

## TrainedModel › toJSON

The object **save** writes (and `JSON.stringify(trainedModel)` gives): store it anywhere, and read it back with `Model.fromJSON`.

Signature:
```ts
toJSON(): Record<string, unknown>;
```

Returns:
- **result** (`Record<string, unknown>`): The model file's object.

Example:
```ts
import { Model } from "spinoml/models";

const trainedModel = await Model.load("churn_model.json");
const modelFileObject = trainedModel.toJSON();
console.log(Object.keys(modelFileObject));
```
