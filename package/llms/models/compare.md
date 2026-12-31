# Several models

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## predictMany

Predicts the same rows with several models, one job per model on the worker threads: the outputs are each `trainedModel.predict(...)`'s.

Signature:
```ts
function predictMany(models: readonly TrainedModel[], data: Row | readonly Row[] | string | Dataset, rowSelection?: RowSelection, options?: PredictOptions): Promise<ModelOutput[]>;
```

Parameters:
- **models** (`readonly TrainedModel[]`; required): The models.
- **data** (`Row | readonly Row[] | string | Dataset`; required): The rows: one object, an array of objects, a Dataset, or a file's path. `{ column_name: value }`, as `JSON.parse` gives them. A value is a string, a number, a bigint, a boolean, a `Date` or null. `null`, `undefined`, `NaN`, an empty string and an absent key are missing values. A key written in another way (`Income` for `income`) is refused.
- **rowSelection** (`RowSelection`; optional, default `null`): Which rows: all of them, a list, or a range. - `null`: every row. • A list of row numbers, from 0. A negative one counts from the end: `[0, 5, -1]`. • A range, as a slice in Python: `{ start: 0, stop: 50, step: 2 }`. A selection with no row, or with a row that doesn't exist, throws `RowSelectionError`.
  - **start** (`number | null`; optional, default `0`): The first row. A negative number counts from the end.
  - **stop** (`number | null`; optional, default the number of rows): The row after the last one. A negative number counts from the end.
  - **step** (`number | null`; optional, default `1`): One row in **step**. A negative number goes backwards, and 0 is refused.
- **options** (`PredictOptions`; optional, default `{}`): As **predict**'s.
  - (Its fields: in llms/models/predict.md, under TrainedModel › predict › options.)

Returns:
- **result** (`Promise<ModelOutput[]>`): One output per model, in the order of **models**.
  - (Its fields: in llms/models/predict.md, under TrainedModel › predict › result.)

Example:
```ts
import { Model, predictMany } from "spinoml/models";

const trainedModels = [await Model.load("logistic_model.json"), await Model.load("forest_model.json")];
const modelOutputs = await predictMany(trainedModels, "test.csv");
console.log(modelOutputs.map((modelOutput) => modelOutput.metrics.values));
```

## compareModels

Compares the models of `predictMany`'s outputs: a statistical test for every pair of models, and the standings per metric.

Signature:
```ts
function compareModels(outputs: readonly ModelOutput[]): Promise<ModelComparison>;
```

Parameters:
- **outputs** (`readonly ModelOutput[]`; required): Outputs of the same rows (with the true values).

Returns:
- **result** (`Promise<ModelComparison>`): The comparison.
  - **formatVersion** (`string`): The version of this description.
  - **pairs** (`PredictionPair[]`): Every pair of models, with the tests that apply to them.
    - **a** (`string`): The first model: its file's name if it has one, and its algorithm's id.
    - **b** (`string`): The second model.
    - **comparison** (`object`): The tests for classes, and what was compared.
      - **comparable** (`boolean`): Whether the two models can be compared.
      - **reason** (`string | undefined`): Why they can't be.
      - **metric** (`string`): The metric compared.
      - **higherIsBetter** (`boolean`): Whether a larger value is better.
      - **evalSet** (`string`): The rows used.
      - **differences** (`object[]`): What differs between the two models.
        - **field** (`string`): The setting.
        - **a, b** (`string`): Its value in each model.
      - **mcnemar** (`object | null`): Classes: McNemar's test on the right and wrong answers.
        - **statistic** (`number`): The value of the test.
        - **pValue** (`number`): The p-value: a small one means that chance alone would rarely give such a difference.
        - **exact** (`boolean`): The exact test (few rows).
        - **aRightBWrong, aWrongBRight** (`number`): The rows where only one of the two is right.
        - **rows** (`number`): The rows compared.
      - **delong** (`object | null`): Two classes, with probabilities: DeLong's test on the ROC AUC.
        - **aucA, aucB** (`number`): The two areas.
        - **z, pValue, se** (`number`): The statistic, its p-value, and the standard error of the difference.
        - **rows** (`number`): The rows compared.
      - **folds** (`object | null`): The scores of each part of a cross-validation. Always null here: the models are compared on the same rows.
        - **a, b** (`number[]`): The scores of each model.
      - **pairedT** (`object | null`): The t-test on these scores: always null here.
        - **statistic** (`number`): The value of the test.
        - **pValue** (`number`): The p-value: a small one means that chance alone would rarely give such a difference.
        - **df** (`number`): The degrees of freedom.
        - **meanDifference** (`number`): The mean difference.
      - **correctedT** (`object | null`): The corrected t-test on these scores: always null here.
        - **statistic** (`number`): The value of the test.
        - **pValue** (`number`): The p-value: a small one means that chance alone would rarely give such a difference.
        - **df** (`number`): The degrees of freedom.
        - **meanDifference** (`number`): The mean difference.
        - **testTrainRatio** (`number`): The test rows divided by the training rows.
      - **wilcoxon** (`object | null`): The Wilcoxon test on these scores: always null here.
        - **statistic** (`number`): The value of the test.
        - **pValue** (`number`): The p-value: a small one means that chance alone would rarely give such a difference.
        - **exact** (`boolean`): The exact test (few values).
      - **notes** (`string[]`): What to know.
    - **errorTests** (`object | null`): Regression: the tests on the absolute errors, row by row.
      - **rows** (`number`): The rows compared.
      - **pairedT** (`object | null`): The paired t-test.
        - **statistic** (`number`): The value of the test.
        - **pValue** (`number`): The p-value: a small one means that chance alone would rarely give such a difference.
        - **df** (`number`): Its degrees of freedom.
        - **meanDifference** (`number`): The error of the first model minus that of the second: below 0, the first is closer.
      - **wilcoxon** (`object | null`): The Wilcoxon signed-rank test.
        - **statistic** (`number`): The value of the test.
        - **pValue** (`number`): The p-value: a small one means that chance alone would rarely give such a difference.
        - **exact** (`boolean`): The exact test (few rows).
  - **ranking** (`RankingView | null`): The models in order, for each metric; null without true values.
    - **metrics** (`object[]`): Each metric that can rank models.
      - **id** (`string`): The metric's id.
      - **label** (`string`): Its name, to show.
      - **direction** (`string`): Which values are better.
        - `"higher"`: A larger value is better.
        - `"lower"`: A smaller value is better.
        - `"none"`: Neither: the metric only describes.
      - **standings** (`object[]`): The models, the best first.
        - **model** (`string`): The model.
        - **value** (`number | null`): Its value.
        - **rank** (`number | null`): Its rank: 1 is the best, and equal values share a rank.
        - **place** (`string | null`): Its rank as a text, to show.

Example:
```ts
import { Model, compareModels, predictMany } from "spinoml/models";

const trainedModels = [await Model.load("logistic_model.json"), await Model.load("forest_model.json")];
const modelOutputs = await predictMany(trainedModels, "test.csv");
const comparison = await compareModels(modelOutputs);
console.log(comparison.ranking);
```

## PredictionRun

```ts
import { PredictionRun } from "spinoml/models";
```

A `PredictionRun` holds the predictions of several models: their outputs on the same rows, their metrics and the comparison between them, saved as a `spinoml-prediction-run` file. Make one from `predictMany`'s outputs with `PredictionRun.of`, or read one with `PredictionRun.load`.

Example:
```ts
import { Model, PredictionRun, predictMany } from "spinoml/models";

const firstModel = await Model.load("logistic_model.json");
const secondModel = await Model.load("forest_model.json");
const modelOutputs = await predictMany([firstModel, secondModel], "test.csv");
const predictionRun = await PredictionRun.of(modelOutputs);
await predictionRun.save("churn_prediction_run.json");
```

## PredictionRun › Instantiate

A PredictionRun has no public constructor: use `PredictionRun.of`, `PredictionRun.load` or `PredictionRun.fromJSON`.

Properties and methods:
- **dataset** (`object`): The data that were predicted.
  - **name** (`string`): Its name.
  - **fingerprint** (`string`): Its fingerprint.
- **createdAt** (`string`): When (ISO 8601).
- **outputs** (`object[]`): The predictions of each model.
  - **model** (`string`): The name of the model in the run.
  - **rowIds** (`string[]`): The identifiers of the rows.
  - **predictions** (`Array<number | string | boolean>`): Its predictions.
  - **proba** (`number[][] | null`): The probability of each class.
  - **classLabels** (`string[] | null`): The classes.
  - **metrics** (`unknown`): Its metrics, when the rows hold the true values.
- **comparison** (`unknown[]`): The comparison of each pair of models: the fields of **pairs** in `compareModels`.
  - (Its fields: above, under compareModels › result › pairs.)
- `static of(outputs: readonly ModelOutput[]): Promise<PredictionRun>`: The run of predictMany's outputs.
- `static load(file: string): Promise<PredictionRun>`: Read a prediction run file.
- `static fromJSON(value: unknown): Promise<PredictionRun>`: Read a prediction run from memory.
- `models(): Promise<TrainedModel[]>`: The run's models.
- `save(file: string): Promise<string>`: Write the prediction run file.
- `toJSON(): PredictionRunFile`: The file's object.

Example:
```ts
import { PredictionRun } from "spinoml/models";

const predictionRun = await PredictionRun.load("churn_prediction_run.json");
console.log(predictionRun.dataset, predictionRun.outputs.map((output) => output.model));
```

## PredictionRun › of

Builds the run from outputs of the same data (`predictMany`'s), and compares the models.

Signature:
```ts
static of(outputs: readonly ModelOutput[]): Promise<PredictionRun>;
```

Parameters:
- **outputs** (`readonly ModelOutput[]`; required): The models' outputs on the same data.

Returns:
- **result** (`Promise<PredictionRun>`): The run.

Example:
```ts
import { Model, PredictionRun, predictMany } from "spinoml/models";

const trainedModels = [await Model.load("logistic_model.json"), await Model.load("forest_model.json")];
const modelOutputs = await predictMany(trainedModels, "test.csv");
const predictionRun = await PredictionRun.of(modelOutputs);
console.log(predictionRun.comparison);
```

## PredictionRun › load

Reads a `spinoml-prediction-run` file (written by **save**). The file can also be a ZIP that holds one file of this kind.

Signature:
```ts
static load(file: string): Promise<PredictionRun>;
```

Parameters:
- **file** (`string`; required): The file's path.

Returns:
- **result** (`Promise<PredictionRun>`): The run.

Example:
```ts
import { PredictionRun } from "spinoml/models";

const predictionRun = await PredictionRun.load("churn_prediction_run.json");
console.log(predictionRun.createdAt);
```

## PredictionRun › fromJSON

Reads a prediction run kept outside a file, such as in a database.

Signature:
```ts
static fromJSON(value: unknown): Promise<PredictionRun>;
```

Parameters:
- **value** (`unknown`; required): The object **toJSON** gives, its JSON text, or the file's bytes.

Returns:
- **result** (`Promise<PredictionRun>`): The run.

Example:
```ts
import { PredictionRun } from "spinoml/models";

const savedRun = await PredictionRun.load("churn_prediction_run.json");
const storedText = JSON.stringify(savedRun.toJSON());
const predictionRun = await PredictionRun.fromJSON(storedText);
console.log(predictionRun.createdAt);
```

## PredictionRun › models

The models stored in the run.

Signature:
```ts
models(): Promise<TrainedModel[]>;
```

Returns:
- **result** (`Promise<TrainedModel[]>`): The trained models.

Example:
```ts
import { PredictionRun } from "spinoml/models";

const predictionRun = await PredictionRun.load("churn_prediction_run.json");
const trainedModels = await predictionRun.models();
console.log(trainedModels.map((trainedModel) => trainedModel.algorithmId));
```

## PredictionRun › save

Writes the `spinoml-prediction-run` file, which `PredictionRun.load` reads. `.json` is added to a name without an extension.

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
import { PredictionRun } from "spinoml/models";

const predictionRun = await PredictionRun.load("churn_prediction_run.json");
const writtenPath = await predictionRun.save("churn_prediction_run_copy.json");
console.log(writtenPath);
```

## PredictionRun › toJSON

The object **save** writes.

Signature:
```ts
toJSON(): PredictionRunFile;
```

Returns:
- **result** (`PredictionRunFile`): The file's object.

Example:
```ts
import { PredictionRun } from "spinoml/models";

const predictionRun = await PredictionRun.load("churn_prediction_run.json");
console.log(JSON.stringify(predictionRun.toJSON()).length);
```
