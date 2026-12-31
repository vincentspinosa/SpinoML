# Preprocessing: Split

Each operation is a step of a script, `script.add("<id>", { columns, …settings })`, given to a training (llms/data/scripts.md), or a function called on a dataset, `await fn(dataset, { columns, …settings })`. The settings are the same.

## split_train_test (function splitTrainTest)

Split train / test: Random (optionally stratified) train / test partition, reproducible from the seed. Following fitted steps learn on train only.

Matches `sklearn.model_selection.train_test_split(test_size, shuffle, stratify, random_state)`.

The step splits the rows: it returns the parts, not one dataset.

Settings:
- **test** (`number`; optional, default `0.2`): Share of the rows in the test part (0.2: 20 %). A number > 0 and < 1.
- **stratify** (`"none" | "target" | "column"`; optional, default `"none"`): Keep the same shares in every part.
  - `"none"`: The rows are drawn without looking at any column.
  - `"target"`: Every part has the same share of each class of the target.
  - `"column"`: Every part has the same share of each category of **stratifyColumn**.
- **stratifyColumn** (`string | number | null`; optional, default `null`): Keep the same shares of this column's categories in every part. The name of a column, or its number from 0. `null` is accepted. Only when **stratify** is `"column"`: refused otherwise.
- **stratifyBins** (`number`; optional, default `5`): For a column of numbers with more than 20 values: the number of groups it is cut into. A whole number ≥ 2 and ≤ 50. Only when **stratify** is `"target"` or `"column"`: refused otherwise.
- **shuffle** (`boolean`; optional, default `true`): Shuffle the rows first. false keeps their order.
- **seed** (`string | number | bigint`; optional, default `"0"`): The same seed gives the same result again. Digits only: a text such as `"42"`, a whole number or a bigint.

Returns the parts:
- **train** (`Dataset`): The training part.
- **validation** (`Dataset | undefined`): The validation part, when the split makes one.
- **test** (`Dataset | undefined`): The test part, when the split makes one.

### Differences from the reference

- Partition sizes: Rows are apportioned by largest remainder on the proportions (floors first, then the leftover rows to the largest fractional parts, ties to the earlier partition). scikit-learn's train_test_split rounds test_size·n up instead, so a partition can differ by one row (30 rows, 0.15 / 0.15: 21 / 5 / 4 here, 21 / 4 / 5 there). The exported Python passes SpinoML's exact counts to scikit-learn.

Example:
```ts
import { splitTrainTest } from "spinoml/preprocessing/split";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const splitDatasets = await splitTrainTest(rawDataset, { test: 0.2, stratify: "column", stratifyColumn: "churned", seed: "42" });
console.log(splitDatasets.train.nRows);
```

## split_train_val_test (function splitTrainValTest)

Split train / validation / test: Three partitions (e.g. 60 / 20 / 20): fit on train, tune on validation, report on test.

The step splits the rows: it returns the parts, not one dataset.

Settings:
- **validation** (`number`; optional, default `0.2`): Share of the rows in the validation part. A number > 0 and < 1.
- **test** (`number`; optional, default `0.2`): Share of the rows in the test part. A number > 0 and < 1.
- **stratify** (`"none" | "target" | "column"`; optional, default `"none"`): Keep the same shares in every part.
  - `"none"`: The rows are drawn without looking at any column.
  - `"target"`: Every part has the same share of each class of the target.
  - `"column"`: Every part has the same share of each category of **stratifyColumn**.
- **stratifyColumn** (`string | number | null`; optional, default `null`): Keep the same shares of this column's categories in every part. The name of a column, or its number from 0. `null` is accepted. Only when **stratify** is `"column"`: refused otherwise.
- **stratifyBins** (`number`; optional, default `5`): For a column of numbers with more than 20 values: the number of groups it is cut into. A whole number ≥ 2 and ≤ 50. Only when **stratify** is `"target"` or `"column"`: refused otherwise.
- **shuffle** (`boolean`; optional, default `true`): Shuffle the rows first. false keeps their order.
- **seed** (`string | number | bigint`; optional, default `"0"`): The same seed gives the same result again. Digits only: a text such as `"42"`, a whole number or a bigint.

Returns the parts:
- **train** (`Dataset`): The training part.
- **validation** (`Dataset | undefined`): The validation part, when the split makes one.
- **test** (`Dataset | undefined`): The test part, when the split makes one.

### Differences from the reference

- Partition sizes: Rows are apportioned by largest remainder on the proportions (floors first, then the leftover rows to the largest fractional parts, ties to the earlier partition). scikit-learn's train_test_split rounds test_size·n up instead, so a partition can differ by one row (30 rows, 0.15 / 0.15: 21 / 5 / 4 here, 21 / 4 / 5 there). The exported Python passes SpinoML's exact counts to scikit-learn.

Example:
```ts
import { splitTrainValTest } from "spinoml/preprocessing/split";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const splitDatasets = await splitTrainValTest(rawDataset, { validation: 0.15, test: 0.15, seed: "42" });
console.log(splitDatasets.train.nRows);
```

## split_temporal (function splitTemporal)

Temporal split: Earliest rows for training, latest for validation / test (never shuffled). Rows must be sorted by the time column.

Matches `time-ordered holdout`.

The step splits the rows: it returns the parts, not one dataset.

Settings:
- **timeColumn** (`string | number | null`; optional, default `null`): null: the column with the role time. The name of a column, or its number from 0.
- **validation** (`number`; optional, default `0`): Share of the rows in the validation part, just before the test part (0: none). A number ≥ 0 and ≤ 1.
- **test** (`number`; optional, default `0.2`): Share of the rows in the test part: the most recent ones. A number > 0 and < 1.

Returns the parts:
- **train** (`Dataset`): The training part.
- **validation** (`Dataset | undefined`): The validation part, when the split makes one.
- **test** (`Dataset | undefined`): The test part, when the split makes one.

### Differences from the reference

- Partition sizes: Rows are apportioned by largest remainder on the proportions (floors first, then the leftover rows to the largest fractional parts, ties to the earlier partition). scikit-learn's train_test_split rounds test_size·n up instead, so a partition can differ by one row (30 rows, 0.15 / 0.15: 21 / 5 / 4 here, 21 / 4 / 5 there). The exported Python passes SpinoML's exact counts to scikit-learn.

Example:
```ts
import { splitTemporal } from "spinoml/preprocessing/split";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const splitDatasets = await splitTemporal(rawDataset, { timeColumn: "signup_date", test: 0.2 });
console.log(splitDatasets.train.nRows);
```

## split_group (function splitGroup)

Group split: Whole groups (patients, sites, users…) go to train or test, never both — avoids leakage between related rows. The test share is in groups; the row ratio is reported.

Matches `sklearn.model_selection.GroupShuffleSplit`.

The step splits the rows: it returns the parts, not one dataset.

Settings:
- **groupColumn** (`string | number | null`; optional, default `null`): null: the column with the role group. The name of a column, or its number from 0.
- **test** (`number`; optional, default `0.2`): Share of the groups in the test part. A number > 0 and < 1.
- **shuffle** (`boolean`; optional, default `true`): Draw the groups at random. false keeps their order.
- **seed** (`string | number | bigint`; optional, default `"0"`): The same seed gives the same result again. Digits only: a text such as `"42"`, a whole number or a bigint.

Returns the parts:
- **train** (`Dataset`): The training part.
- **validation** (`Dataset | undefined`): The validation part, when the split makes one.
- **test** (`Dataset | undefined`): The test part, when the split makes one.

Example:
```ts
import { splitGroup } from "spinoml/preprocessing/split";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const splitDatasets = await splitGroup(rawDataset, { groupColumn: "city", test: 0.2, seed: "42" });
console.log(splitDatasets.train.nRows);
```
