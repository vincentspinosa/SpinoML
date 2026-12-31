# Preparation scripts

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## Preparing data for a model

A model learns from numbers, without missing values, and often on similar scales. Preparing the data is what makes a real table fit for a model: keep the useful columns, fill missing values, turn categories into numbers, scale.

In SpinoML, this is a **script**: a `DataScript`, an ordered list of steps. Each step is one of the operations of [spinoml/preprocessing](llms/preprocessing.md), given by its id.

```ts
import { DataScript } from "spinoml";

const script = new DataScript("Customers")
  .add("keep_columns", { columns: ["age", "income", "city", "churned"] })
  .add("impute_simple", { columns: ["income"], strategy: "median" })
  .add("one_hot", { columns: ["city"] })
  .add("scale_standard", { columns: ["age", "income"] });
await script.save("customers_script.json");
```

`script.validate(dataset)` says what is wrong before anything runs, for example a column that an earlier step removed.

### New categories

One day, a row will hold a category that the training never saw. By default, `one_hot` refuses it, and the message names it: a spelling mistake (`Male` for `male`) doesn't become a silent wrong answer. A rare category causes the same error during a cross-validation, when all its rows are in the test part. Choose what to do in the script:

- `.add("rare_group", { columns: ["city"], minCount: 10 })` before `one_hot`: the rare categories, and the new ones, become `Other`.
- `.add("one_hot", { columns: ["city"], handleUnknown: "ignore" })`: a new category is none of the known ones.

An operation that makes columns names them after the first one, such as `city_Paris` or `name_extract`. Its page gives the names, and `rename_column` changes one.

### The split comes first

A model must be measured on rows it has not seen. The preparation must not see them either.

Many steps learn from the data: a scaler learns a mean, an imputer a median, an encoder the list of the categories. If they learn from every row, information about the test rows reaches the model, and its scores are too good to be true. This is called a leak.

SpinoML splits the rows before the steps that learn, and those steps learn from the training rows only. They are then applied, unchanged, to the other rows. There are two ways to do it:

#### Give the script to the training

This is the simplest, and the safest: the script learns again inside every training part, even in a cross-validation.

```ts
import { Dataset, DataScript, RandomForestClassifier } from "spinoml";

const dataset = await Dataset.load("customers.csv");
const script = await DataScript.load("customers_script.json");
const result = await new RandomForestClassifier().train("churned", dataset, { script });
console.log(result.summary);
```

#### Let the script split the data

When you want the parts themselves, for example as files:

```ts
import { DataScript, type SplitDatasets } from "spinoml";

const script = await DataScript.load("customers_script.json");
script.output = { mode: "train_val_test", percentages: [70, 15, 15], stratifyBy: "churned", seed: "42" };
const parts = (await script.run("customers.csv")) as SplitDatasets;
console.log(parts.train.nRows, parts.validation?.nRows, parts.test?.nRows);
```

**stratifyBy** keeps the same share of each class in every part.

### New data

The script prepares the training data. For new data, there is nothing to run: give the rows to **predict** as they are. The trained model holds the steps, with the values that they learned, and applies them itself.

> [!WARNING]
> Do not run the script on new rows: it would learn new values from them, and the predictions would be wrong. [Give new data as they are](llms/models/predict.md) shows what to give in each case.

### One step at a time

Each operation is also a function that takes a dataset and returns a new one: `scaleStandard(dataset, { columns: ["age"] })`. Called this way, a step that learns from the data learns from every row: fine to explore the data, not to measure a model. A dataset made this way says so in **explorationFit**. A model trained on it keeps these steps too, and applies them to new rows.

### Several datasets

A script can combine several datasets, named by letters: the first is `A`, the second `B`, and so on.

```ts
import { Dataset, DataScript } from "spinoml";

const [customers, orders] = await Dataset.loadMany(["customers.csv", "orders.csv"]);
const script = new DataScript("Customers and orders")
  .add("drop_duplicates", { inputs: ["B"], columns: ["customer_id"] })
  .add("join", { inputs: ["A", "B"], how: "left", leftKeys: ["customer_id"], rightKeys: ["customer_id"] });
const joinedDataset = await script.run([customers!, orders!]);
console.log(joinedDataset);
```

- **inputs** says which dataset a step works on. Without it, the step works on `A`.
- A step that combines two datasets (`join`, `concat_rows`) writes its result in the first one, and uses up the second.
- One table must remain at the split, and at the end of the script.

> [!IMPORTANT]
> Combine the datasets in a script of their own (with the `group_by` that comes before the join, if there is one), and give the other steps to **train** as its **script**. The model keeps the steps that come after the join, not the join itself: for new customers, run the first script on the new files, and give the dataset that it makes to **predict**. As plain objects, new rows have the columns of the joined table.

The table has the columns of both datasets, the two key columns included when their names differ. A column that exists in both gets `_right` at the end of its name for the second one.

### Forecasting from past values

To predict tomorrow's sales from those of the last days, make the past values with `lag`, in the script given to **train**, and measure on the most recent rows with a `temporal` split:

```ts
import { DataScript, Dataset, LinearRegression } from "spinoml";

const dataset = await Dataset.load("daily_sales.csv", { roles: { day: "time" } });

const script = new DataScript("Past values").add("sort_rows", { columns: ["day"] });
for (let days = 1; days <= 7; days++) script.add("lag", { columns: ["sales"], periods: days });
script
  .add("date_parts", { columns: ["day"], parts: ["dayofweek"] })
  .add("drop_rows_missing", { columns: ["sales_lag7"] });

const result = await new LinearRegression().train("sales", dataset, {
  script,
  protocol: { kind: "temporal", test: 0.2, timeColumn: "day" },
});
console.log(result.summary.test);

const lastDays = dataset.rows().slice(-7);
const tomorrow = { day: "2026-07-01", sales: null };
const output = await result.model.predict([...lastDays, tomorrow], { start: -1 });
console.log(output.predictions[0]);
```

- The first rows have no past values: `drop_rows_missing` leaves them out of the training.
- The first rows of the test read the last ones of the training, as they will in real life. No row reads a later one.
- To predict, give as many past rows as the longest `lag`, then the new row. `{ start: -1 }` asks for the last row only.
- The other columns are features too, and their value for tomorrow must be given. Leave out those that you will not know in time, such as the temperature: `roles: { day: "time", temperature: "exclude" }`.
- To predict several days, predict the first one, write its prediction in its row, add the next day, and so on.
- `lag` counts rows, not days: the file must have one row for each day. With several shops or products, `groupBy` keeps their values apart.
- Compare the error with a simple answer, such as the value of 7 days before.
- A tree model (a random forest, a gradient boosting) never predicts beyond the values it has seen. For sales that keep growing, start with a linear model.

### Keeping and reusing a script

`script.save("script.json")` writes the steps and their settings, and `DataScript.load` reads them. `script.toJSON()` and `DataScript.fromJSON(value)` do the same without a file. Keep a script to train again, not to predict: the model holds its steps, and the values that they learned.

A trained model keeps the steps that prepared its training data, with the values they learned: you do not need the script to predict. See [How predictions work](llms/models/predict.md).

## DataScript

A `DataScript` is a preprocessing script: an ordered list of steps (each one a preprocessing operation and its settings) and an **output** that says what the script produces (the whole dataset, or train / validation / test parts).

This is the recommended way to preprocess data for a model: when the script splits the data, the split comes first and the steps that learn from the data (a scaler, an imputer…) learn from the training part only, so nothing leaks into the evaluation. Calling the preprocessing functions one by one learns from every row.

Build one with **add**, check it with **validate**, run it with **run** (or `Data.run`), and save it with **save**.

Example:
```ts
import { DataScript } from "spinoml/data";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv", { target: "churned" });
const script = new DataScript("Customers");
script.add("drop_columns", { columns: ["email"] }).add("scale_minmax", { columns: ["age", "income"], low: 0, high: 1 });
script.output = { mode: "train_val", percentages: [80, 20], stratifyBy: null };
const splitDatasets = await script.run(rawDataset);
console.log(splitDatasets);
await script.save("customers_split_script.json");
```

## DataScript › Instantiate

`new DataScript(name)` creates an empty script (no step; it produces the whole dataset). A script can also be read from a file (`DataScript.load`) or from memory (`DataScript.fromJSON`).

Signature:
```ts
new DataScript(name?: string);
```

Parameters:
- **name** (`string`; optional, default `"Script"`): The script's name (a non-empty string).

Properties and methods:
- **name** (`string`): The script's name.
- **steps** (`ReadonlyArray<StepView>`): The steps, in order.
  - **index** (`number`): Its position, from 0.
  - **opId** (`string`): Its operation, for example `scale_minmax`.
  - **label** (`string`): The name of the operation, to show.
  - **columns** (`Record<string, unknown>`): The columns it works on.
    - (Its fields: in llms/preprocessing.md, under Choosing the columns › columns.)
  - **params** (`Record<string, unknown>`): Its settings, by name.
  - **fitOn** (`"train" | "all"`): The rows it learns from.
    - `"train"`: The training rows.
    - `"all"`: Every row.
  - **enabled** (`boolean`): Whether it runs.
  - **keepOutput** (`boolean`): Whether its dataset is given too.
  - **inputs** (`string[]`): The letters of the datasets it reads.
  - **note** (`string | null`): Its note.
- **output** (`ScriptOutput`): What the script produces (it can be set).
  - **mode** (`"full" | "train_test" | "train_val" | "train_val_test"`; required): The whole dataset, or its parts.
    - `"full"`: The whole dataset.
    - `"train_test"`: A training part and a test part (80 / 20).
    - `"train_val"`: A training part and a validation part (80 / 20).
    - `"train_val_test"`: The three parts (70 / 15 / 15).
  - **percentages** (`number[]`; optional, default 80 / 20, or 70 / 15 / 15): The percentage of the rows in each part, in the order of the parts. They add up to 100: `[70, 15, 15]`.
  - **stratifyBy** (`string | null | false`; optional, default `false`): Keep the same share of each value of a column in every part. - The name of the column. • `null`: the target. • `false`: the rows are drawn without looking at any column.
  - **seed** (`string | number`; optional, default `"0"`): The seed of the split: digits only.
  - **intermediate** (`"same" | "full"`; optional, default `"same"`): What the steps marked **keepOutput** give.
    - `"same"`: Their dataset, split like the final one.
    - `"full"`: Their whole dataset.
- `static load(file: string): Promise<DataScript>`: Read a script file.
- `static fromJSON(value: unknown): Promise<DataScript>`: A script from memory.
- `add(opId: string, options?): DataScript`: Add a step.
- `remove(index: number): DataScript`: Remove a step.
- `move(index: number, by: -1 | 1): DataScript`: Move a step up or down.
- `validate(data: Dataset | Dataset[]): ValidationReport`: Check the script on these data without running it.
- `run(data, outputFile?, options?): Promise<…>`: Run the script.
- `save(file: string): Promise<string>`: Write the script file.
- `toJSON(): ScriptFile`: The script file's JSON object.

Example:
```ts
import { DataScript } from "spinoml/data";

const script = new DataScript("Customers");
console.log(script.name, script.steps.length, script.output);
```

## DataScript › load

Reads a script file written by **save**. An unknown or newer format throws `UnsupportedFormatError`; an invalid file throws `ScriptFormatError`. The file can also be a ZIP that holds one file of this kind.

Signature:
```ts
static load(file: string): Promise<DataScript>;
```

Parameters:
- **file** (`string`; required): The script file's path.

Returns:
- **result** (`Promise<DataScript>`): The script.

Example:
```ts
import { DataScript } from "spinoml/data";

const script = await DataScript.load("customers_script.json");
console.log(script.steps);
```

## DataScript › fromJSON

The same as **load**, for a script kept in a database or received by an API.

Signature:
```ts
static fromJSON(value: unknown): Promise<DataScript>;
```

Parameters:
- **value** (`unknown`; required): The script's JSON object, its text, or the file's bytes.

Returns:
- **result** (`Promise<DataScript>`): The script.

Example:
```ts
import { DataScript } from "spinoml/data";

const storedText = JSON.stringify(new DataScript("Customers").add("drop_duplicates"));
const script = await DataScript.fromJSON(storedText);
console.log(script.name);
```

## DataScript › add

Adds a step at the end: **opId** is the operation's id (each preprocessing function's page names it, for example `scale_minmax` for `scaleMinmax`), and **options** holds the step's settings and the operation's parameters. Unknown parameters and invalid values throw `OptionError`. Returns the script, so calls can be chained. The operations: [spinoml/preprocessing](llms/preprocessing.md).

Signature:
```ts
add(opId: string, options?: { columns?, inputs?, fitOn?, keepOutput?, note?, enabled?, [param: string]: unknown }): DataScript;
```

Parameters:
- **opId** (`string`; required): The operation's id, for example "impute_simple".
- **options** (`object`; optional, default `{}`): The step's settings and the operation's parameters.
  - **columns** (`ColumnSelectorInput`; optional, default none for most steps): The columns the step works on. Give a list of names, or of numbers from 0: `["age", "income"]`, `[0, 3]`. Or choose columns by what they are: `{ rules: [{ by: "type", types: ["numeric"] }] }` takes every numeric column. Rules take the features only: name a column that has another role (`"target"`, `"id"`, `"weight"`…).
    - `"union"`: Only for `concat_rows`: every column of the datasets.
    - `"intersection"`: Only for `concat_rows`: the columns that all the datasets have.
    - (Its fields: in llms/preprocessing.md, under Choosing the columns › columns.)
  - **inputs** (`string[]`; optional, default `["A"]`): The datasets the step reads, by letter. The first dataset given to **run** is `"A"`, the second `"B"`… A step that combines two datasets (`join`, `concat_rows`) takes two letters: `["A", "B"]`.
  - **fitOn** (`"train" | "all"`; optional, default `"train"`): The rows that a step learns from (a mean, a list of categories…).
    - `"train"`: The training rows, when the script or the training splits the data: nothing leaks.
    - `"all"`: Every row.
  - **keepOutput** (`boolean`; optional, default `false`): Also give the dataset after this step, in **stepOutputs** of the result.
  - **note** (`string`; optional): A note, kept with the step.
  - **enabled** (`boolean`; optional, default `true`): Whether the step runs.
    - `true`: It runs.
    - `false`: It stays in the script, and does nothing.
  - **[setting]** (`unknown`; optional): The settings of the operation, at the same level. They have the names and values of the operation's function: `scale_minmax` takes **low**, **high** and **clip**, as `scaleMinmax`. [spinoml/preprocessing](llms/preprocessing.md) gives them all.

Returns:
- **result** (`DataScript`): The same script (for chaining).

Example:
```ts
import { DataScript } from "spinoml/data";

const script = new DataScript("Customers");
script.add("impute_simple", { columns: ["income"], strategy: "median" }).add("scale_standard", { columns: ["age", "income"] });
console.log(script.steps.map((step) => step.opId));
```

## DataScript › remove

Removes the step at **index**. Returns the script.

Signature:
```ts
remove(index: number): DataScript;
```

Parameters:
- **index** (`number`; required): The step's 0-based position.

Returns:
- **result** (`DataScript`): The same script.

Example:
```ts
import { DataScript } from "spinoml/data";

const script = await DataScript.load("customers_script.json");
script.remove(0);
console.log(script.steps.length);
```

## DataScript › move

Moves the step at **index** one place earlier (-1) or later (1). Returns the script.

Signature:
```ts
move(index: number, by: -1 | 1): DataScript;
```

Parameters:
- **index** (`number`; required): The step's 0-based position.
- **by** (`-1 | 1`; required): Which way.
  - `1`: One place later.
  - `-1`: One place earlier.

Returns:
- **result** (`DataScript`): The same script.

Example:
```ts
import { DataScript } from "spinoml/data";

const script = await DataScript.load("customers_script.json");
script.move(1, -1);
console.log(script.steps.map((step) => step.label));
```

## DataScript › validate

Checks each step's settings against the data's columns and types, the inputs, and the **output**.

Signature:
```ts
validate(data: Dataset | Dataset[]): ValidationReport;
```

Parameters:
- **data** (`Dataset | Dataset[]`; required): The data the script would run on (several datasets for a script with several inputs).

Returns:
- **result** (`ValidationReport`): What is wrong, if anything.
  - **ok** (`boolean`): true: the script can run on these data.
  - **steps** (`object[]`): The problems of each step.
    - **index** (`number`): The position of the step, from 0.
    - **opId** (`string`): Its operation.
    - **errors** (`string[]`): What stops it.
    - **warnings** (`string[]`): What to know.
  - **inputErrors** (`string[]`): With several datasets: what stops the run (datasets that are not combined, unknown letters).
  - **unmatchedColumns** (`string[]`): The columns that the script names and the data do not have.
  - **outputErrors** (`string[]`): What is wrong in **output** (percentages, split).

Example:
```ts
import { DataScript } from "spinoml/data";
import { Dataset } from "spinoml/data";

const script = await DataScript.load("customers_script.json");
const rawDataset = await Dataset.load("customers.csv");
const validationReport = script.validate(rawDataset);
console.log(validationReport.ok, validationReport.unmatchedColumns);
```

## DataScript › run

Runs the script: the split first (when **output** asks for parts), then every step. Several datasets are the script's inputs A, B, C… when it combines them; otherwise each one is run on its own. With **outputFile**, the result is also written (the parts as `<name>_train.csv`, `<name>_validation.csv`…). Problems throw `ScriptValidationError`, `ScriptInputError` or `SplitError`.

Run a script on the data of a training, never on new rows to predict: its steps would learn new values from them. The trained model prepares them itself.

Signature:
```ts
run(data: Dataset | Dataset[] | string | string[], outputFile?: string | string[] | null, options?: RunOptions): Promise<Dataset | SplitDatasets | Array<Dataset | SplitDatasets>>;
```

Parameters:
- **data** (`Dataset | Dataset[] | string | string[]`; required): The data: Datasets, or file paths (read as `Dataset.load` reads them).
- **outputFile** (`string | string[] | null`; optional, default `null`): Where to write the result: a path, a base name for the parts, or one per dataset; null writes nothing.
- **options** (`RunOptions`; optional, default `{}`): How the script runs.
  - **untilStep** (`number`; optional, default the last step): Stop after this step (its position, from 0).
  - **confirmRowOrder** (`boolean`; optional, default `true`): Whether the rows are in the right order for the steps that read their neighbours (`lag`, `rolling`…).
    - `true`: They are: the steps use the order of the file.
    - `false`: Such a step is refused.
  - **signal** (`AbortSignal`; optional): Stops the run when it is aborted: it then throws `CancelledError`.

Returns:
- **result** (`Promise<Dataset | SplitDatasets | Array<Dataset | SplitDatasets>>`): The new dataset; its parts when the script splits; one result per dataset when **data** is a list of datasets run one by one.
  - **train** (`Dataset`): The training part.
  - **validation** (`Dataset | undefined`): The validation part, when there is one.
  - **test** (`Dataset | undefined`): The test part, when there is one.
  - **stepOutputs** (`StepOutput[] | undefined`): The datasets after the steps marked **keepOutput**.
    - **stepIndex** (`number`): The position of the step in the script, from 0.
    - **opId** (`string`): The operation of the step, for example `scale_standard`.
    - **dataset** (`Dataset | SplitDatasets`): The dataset after this step: its parts when the script splits, unless **intermediate** is `"full"`.

Example:
```ts
import { DataScript } from "spinoml/data";

const script = await DataScript.load("customers_script.json");
const preprocessingResult = await script.run("customers.csv", "customers_prepared.csv");
console.log(preprocessingResult);
```

## DataScript › save

Writes the script as a JSON file, which `DataScript.load` reads.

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
import { DataScript } from "spinoml/data";

const script = new DataScript("Customers")
  .add("keep_columns", { columns: ["age", "income", "city", "churned"] })
  .add("impute_simple", { columns: ["income"], strategy: "median" })
  .add("one_hot", { columns: ["city"] })
  .add("scale_standard", { columns: ["age", "income"] });
const writtenPath = await script.save("customers_script.json");
console.log(writtenPath);
```

## DataScript › toJSON

The object **save** writes.

Signature:
```ts
toJSON(): ScriptFile;
```

Returns:
- **result** (`ScriptFile`): The object of the file.
  - **format** (`"spinoml-script"`): The kind of file.
    - `"spinoml-script"`: The only value.
  - **formatVersion** (`"1.0.0"`): The version of the format.
    - `"1.0.0"`: The only version.
  - **id** (`string`): An identifier of the script.
  - **name** (`string`): Its name.
  - **steps** (`object[]`): Its steps.
    - **id** (`string`): An identifier of the step.
    - **opId** (`string`): Its operation.
    - **opVersion** (`number`): The version of the operation.
    - **columns** (`Record<string, unknown>`): The columns it works on.
      - (Its fields: in llms/preprocessing.md, under Choosing the columns › columns.)
    - **params** (`Record<string, unknown>`): Its settings, by name.
    - **fitOn** (`"train" | "all"`): The rows it learns from.
      - `"train"`: The training rows.
      - `"all"`: Every row.
    - **enabled** (`boolean`): Whether it runs.
    - **keepOutput** (`boolean`): Whether its dataset is given too.
    - **note** (`string | undefined`): Its note.
    - **inputs** (`string[] | undefined`): The letters of the datasets it reads.
  - **output** (`object | undefined`): What it produces; absent: the whole dataset.
    - **mode** (`"full" | "train_test" | "train_val" | "train_val_test"`): The whole dataset, or its parts.
      - `"full"`: The whole dataset.
      - `"train_test"`: A training part and a test part (80 / 20).
      - `"train_val"`: A training part and a validation part (80 / 20).
      - `"train_val_test"`: The three parts (70 / 15 / 15).
    - **percentages** (`number[]`): The percentage of the rows in each part, in the order of the parts. They add up to 100: `[70, 15, 15]`.
    - **stratifyBy** (`string | null | false`): Keep the same share of each value of a column in every part. - The name of the column. • `null`: the target. • `false`: the rows are drawn without looking at any column.
    - **seed** (`string | number`): The seed of the split: digits only.
    - **intermediate** (`"full" | undefined`): What the steps marked **keepOutput** give.
      - `"full"`: Written only when it is chosen: see `ScriptOutput`.
  - **columnNames** (`Record<string, string> | undefined`): The names of the columns, by identifier.

Example:
```ts
import { DataScript } from "spinoml/data";

const script = new DataScript("Customers");
const scriptObject = script.toJSON();
console.log(JSON.stringify(scriptObject));
```

## Data

`Data` holds one function, `Data.run`: the shortest way to apply a preprocessing script to data. The script can be a `DataScript`, the path of a script file or its object, and the data Datasets or file paths.

Example:
```ts
import { Data } from "spinoml/data";

const preprocessingResult = await Data.run("customers_script.json", "customers.csv", "customers_prepared.csv");
console.log(preprocessingResult);
```

## Data › run

The same as `DataScript.run` (DataScript › run (in this file)), with the script given in any form.

Signature:
```ts
Data.run(script: DataScript | string | object, data: Dataset | string | Array<Dataset | string>, outputFile?: string | string[] | null): Promise<Dataset | SplitDatasets | Array<Dataset | SplitDatasets>>;
```

Parameters:
- **script** (`DataScript | string | object`; required): The script: a DataScript, a script file's path, or its object.
- **data** (`Dataset | string | Array<Dataset | string>`; required): The data: Datasets or file paths.
- **outputFile** (`string | string[] | null`; optional, default `null`): Where to write the result (see DataScript › run).

Returns:
- **result** (`Promise<Dataset | SplitDatasets | Array<Dataset | SplitDatasets>>`): The new dataset; its parts when the script splits; one result per dataset when **data** is a list of datasets run one by one.
  - (Its fields: above, under DataScript › run › result.)

Example:
```ts
import { Data } from "spinoml/data";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const preprocessingResult = await Data.run("customers_script.json", rawDataset);
console.log(preprocessingResult);
```
