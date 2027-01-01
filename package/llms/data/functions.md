# Describe and print data

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## listOperations

Gives the 54 operations, or those of one category, with what each does.

Signature:
```ts
function listOperations(category?: string): OperationSummary[];
```

Parameters:
- **category** (`string`; optional): Only the operations of this category. Without it: every operation.
  - `"feature_selection"`: Feature selection: `drop_columns`, `keep_columns`, `correlation_filter`.
  - `"row_selection"`: Row selection: `filter_rows`, `sample_rows`, `drop_duplicates`, `sort_rows`.
  - `"one_hot"`: One-hot encoding: `one_hot`.
  - `"other_encodings"`: Other encodings: `encode_ordinal`, `rare_group`, `recode`, `target_encode`.
  - `"normalization"`: Normalization: `scale_minmax`.
  - `"scaling"`: Scaling: `scale_standard`, `scale_robust`.
  - `"transform"`: Transform: `log`, `yeo_johnson`, `binning`, `cast`, `rename_column`, `add_row_index`, `polynomial_features`, `group_stats`.
  - `"missing"`: Missing values: `impute_simple`, `impute_knn`, `impute_group`, `missing_indicator`, `fill_forward`, `interpolate_linear`, `drop_rows_missing`.
  - `"outliers"`: Outliers: `outliers`, `outliers_remove_rows`.
  - `"text"`: Text: `text_match`, `text_length`, `text_extract`, `text_case`, `text_replace`, `text_concat`, `text_count`.
  - `"dates"`: Dates: `date_parts`, `date_difference`, `cyclical_encode`, `lag`, `diff`, `rolling`.
  - `"combine"`: Combine datasets: `concat_rows`, `join`.
  - `"reshape"`: Reshape: `group_by`.
  - `"imbalance"`: Class imbalance: `smote`.
  - `"formula"`: New column from a formula: `expression`.
  - `"split"`: Split: `split_train_test`, `split_train_val_test`, `split_temporal`, `split_group`.

Returns:
- **result** (`OperationSummary[]`): The operations.
  - **opId, label** (`string`): The operation.
  - **category** (`string`): Its category.
    - (Its values: above, under listOperations › category.)
  - **categoryLabel** (`string`): The name of the category, to show.
  - **summary** (`string`): What it does.

Example:
```ts
import { listOperations } from "spinoml/data";

const scalingOperations = listOperations("scaling");
console.log(scalingOperations.map((operation) => operation.label));
```

## describeOperation

Gives what an operation does, the columns it takes and every setting with its type, default, limits, choices and help text: build a settings form in your own interface from it.

Signature:
```ts
function describeOperation(opId: string): OperationInfo;
```

Parameters:
- **opId** (`string`; required): The operation's id.

Returns:
- **result** (`OperationInfo`): The description.
  - **opId, label, category, categoryLabel, summary** (`string`): As `listOperations` gives them.
  - **formula, reference, notes** (`string | null`): Its formula, what it was tested against, and what to know.
  - **kind** (`"stateless" | "fitted" | "split"`): How it works.
    - `"stateless"`: It learns nothing: each row is changed by itself.
    - `"fitted"`: It learns from the data (a mean, a list of categories…).
    - `"split"`: It splits the rows.
  - **trainingOnly** (`boolean`): true: used only on the training data, and skipped on new rows.
  - **beforeSplitOnly** (`boolean`): true: refused after a split.
  - **columns** (`object | null`): The columns it takes; null when it has no **columns** option.
    - **min** (`number`): The smallest number of columns.
    - **max** (`number | null`): The largest number; null: no limit.
    - **types** (`string[] | null`): The types it accepts; null: every type.
  - **parameters** (`ParameterInfo[]`): Its settings.
    - **name** (`string`): The name of the setting.
    - **label** (`string`): Its name, to show.
    - **help** (`string | null`): What it does; null when the label says it all.
    - **type** (`string`): What it takes.
      - `"number"`: A number.
      - `"int"`: A whole number.
      - `"bool"`: true or false.
      - `"enum"`: One of **choices**.
      - `"string"`: A text.
      - `"list"`: A list, whose values have the type **items**.
      - `"seed"`: Digits.
      - `"column"`: The name of a column.
      - `"columns"`: A list of names of columns.
      - `"dataset"`: A `Dataset`.
      - `"datasets"`: A list of `Dataset`.
    - **default** (`unknown`): Its value when you leave it out.
    - **choices** (`Array<string | number | boolean | null> | null`): The accepted values; null when it is not a choice.
    - **min, max** (`number | null`): Its limits; null: none.
    - **exclusiveMin, exclusiveMax** (`boolean`): true: the limit itself is refused.
    - **nullable** (`boolean`): Whether `null` is accepted.
    - **items** (`"number" | "string" | null`): The type of the values of a list.
      - `"number"`: Numbers.
      - `"string"`: Texts.
      - `null`: It is not a list.
    - **dependsOn** (`object | null`): It is used only when another setting has one of these values.
      - **name** (`string`): The other setting.
      - **values** (`unknown[]`): Its values.
    - **basic** (`boolean`): true: one of the settings to show first in a form.

Example:
```ts
import { describeOperation } from "spinoml/data";

const operationInfo = describeOperation("impute_knn");
for (const parameter of operationInfo.parameters) console.log(parameter.label, parameter.default, parameter.help);
```

## describeDataset

Gives the number of rows and columns and, for each column, its type, role, missing cells and first values, as plain JSON: show it before anything else, or give it to an assistant. With a path, the file is read as `Dataset.load` reads it, with **options**. A file that must be fixed first is described too: **needsFixing** says why.

Signature:
```ts
function describeDataset(data: string | Dataset, options?: DatasetLoadOptions): Promise<DatasetDescription>;
```

Parameters:
- **data** (`string | Dataset`; required): A Dataset, or the path of a file (read as `Dataset.load` reads it).
- **options** (`DatasetLoadOptions`; optional, default `{}`): How a file is read (with a path only).
  - (Its fields: in llms/data/reading.md, under Dataset › load › options.)

Returns:
- **result** (`Promise<DatasetDescription>`): The description.
  - **rows** (`number`): The data rows (the header, skipped rows, comments and the footer excluded).
  - **cols** (`number`): The columns.
  - **columns** (`object[]`): The columns.
    - **name** (`string`): The column's name.
    - **type** (`string`): Its type.
      - `"Integer"`: Whole numbers.
      - `"Float"`: Decimal numbers.
      - `"Boolean"`: true or false.
      - `"Categorical"`: Categories: a text that repeats, such as a city.
      - `"Text"`: Free text, such as a comment.
      - `"Date"`: A day: `2024-12-31`.
      - `"Datetime"`: A day and a time, to the millisecond: `2024-12-31T18:30:00`.
    - **role** (`string`): Its role.
      - `"feature"`: The models learn from it.
      - `"target"`: The column to predict. One column at most.
      - `"id"`: An identifier: kept beside the data, never given to a model.
      - `"group"`: Rows with the same value belong together (one patient, one customer): `"group_kfold"` keeps them in the same part. One column at most.
      - `"time"`: The order of the rows in time, for `"temporal"` and `"time_series_cv"`. One column at most.
      - `"weight"`: How much each row counts in the training: a number, 0 or more, never missing (0: the row is not used). The models don't learn from it. One column at most.
      - `"stratify"`: Every part of a split gets the same share of each of its values. One column at most.
      - `"exclude"`: Left out of the training.
    - **missing** (`number`): Its missing cells.
    - **unique** (`number`): Its number of different values.
    - **examples** (`CellValue[]`): Its first three values.
  - **warnings** (`string[]`): What to check (as `dataset.warnings`).
  - **needsFixing** (`string[] | null`): Why the file must be fixed with `fixData` first; null when it can be used.

Example:
```ts
import { describeDataset } from "spinoml/data";

const description = await describeDataset("customers.csv");
console.log(description.rows, description.cols);
console.table(description.columns);
```

## printDataset

```ts
import { printDataset } from "spinoml/data";
```

Prints the rows as a text table (the column types under the header), wrapped into groups of columns when it is wider than the terminal. `formatDataset` returns the same text instead.

Signature:
```ts
function printDataset(dataset: Dataset, options?: PrintDatasetOptions): void;
```

Parameters:
- **dataset** (`Dataset`; required): The dataset.
- **options** (`PrintDatasetOptions`; optional, default `{}`): What is printed, and how.
  - **rows** (`number`; optional, default `20`): The number of rows to print.
  - **start** (`number`; optional, default `0`): The first row, from 0. A negative number counts from the end.
  - **step** (`number`; optional, default `1`): Print one row in **step**.
  - **include** (`Array<string | number> | null`; optional, default `null`): Print only these columns: names, or numbers from 0. `null`: every column.
  - **exclude** (`Array<string | number> | null`; optional, default `null`): Print every column but these. `null`: none is left out.
  - **maxColWidth** (`number`; optional, default `24`): The widest a column can be: a longer value is cut and ends with `…`.
  - **width** (`number`; optional, default the terminal's width, else 120): The width of a line: a wider table is printed in several groups of columns.
  - **showTypes** (`boolean`; optional, default `true`): Print the type of each column under its name.
  - **na** (`string`; optional, default `"·"`): What is printed for a missing value.
  - **output** (`object`; optional, default `process.stdout`): Where the text goes: any object with a `write` method, such as a file stream. Only for `printDataset`.
    - `write(text: string): unknown`: Receives the text.

Returns:
- **result** (`void`): Nothing: the table is written to `options.output`.

Example:
```ts
import { printDataset, Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
printDataset(dataset, { rows: 10, include: ["age", "income", "churned"] });
```

## formatDataset

```ts
import { formatDataset } from "spinoml/data";
```

Returns the table `printDataset` prints, as a string.

Signature:
```ts
function formatDataset(dataset: Dataset, options?: PrintDatasetOptions): string;
```

Parameters:
- **dataset** (`Dataset`; required): The dataset.
- **options** (`PrintDatasetOptions`; optional, default `{}`): What is shown, and how (not **output**).
  - **rows** (`number`; optional, default `20`): The number of rows to print.
  - **start** (`number`; optional, default `0`): The first row, from 0. A negative number counts from the end.
  - **step** (`number`; optional, default `1`): Print one row in **step**.
  - **include** (`Array<string | number> | null`; optional, default `null`): Print only these columns: names, or numbers from 0. `null`: every column.
  - **exclude** (`Array<string | number> | null`; optional, default `null`): Print every column but these. `null`: none is left out.
  - **maxColWidth** (`number`; optional, default `24`): The widest a column can be: a longer value is cut and ends with `…`.
  - **width** (`number`; optional, default the terminal's width, else 120): The width of a line: a wider table is printed in several groups of columns.
  - **showTypes** (`boolean`; optional, default `true`): Print the type of each column under its name.
  - **na** (`string`; optional, default `"·"`): What is printed for a missing value.

Returns:
- **result** (`string`): The table.

Example:
```ts
import { formatDataset, Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
const tableText = formatDataset(dataset, { start: -5, rows: 5 });
console.log(tableText);
```

## printProfile

```ts
import { printProfile } from "spinoml/data";
```

Prints the profile's summary, frequencies and missing values. `formatProfile` returns the same text instead.

Signature:
```ts
function printProfile(dataset: Dataset, options?: PrintProfileOptions): void;
```

Parameters:
- **dataset** (`Dataset`; required): The dataset.
- **options** (`PrintProfileOptions`; optional, default `{}`): What is printed.
  - **sections** (`Array<"summary" | "frequencies" | "missing">`; optional, default `["summary", "frequencies", "missing"]`): The parts of the profile to print.
    - `"summary"`: The statistics of each column.
    - `"frequencies"`: The categories and their counts.
    - `"missing"`: The missing values.
  - **width** (`number`; optional, default the terminal's width, else 120): The width of a line.
  - **output** (`object`; optional, default `process.stdout`): Where the text goes: any object with a `write` method, such as a file stream. Only for `printProfile`.
    - `write(text: string): unknown`: Receives the text.

Returns:
- **result** (`void`): Nothing: the profile is written to `options.output`.

Example:
```ts
import { printProfile, Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
printProfile(dataset, { sections: ["summary", "missing"] });
```

## formatProfile

```ts
import { formatProfile } from "spinoml/data";
```

Returns the text `printProfile` prints.

Signature:
```ts
function formatProfile(dataset: Dataset, options?: PrintProfileOptions): string;
```

Parameters:
- **dataset** (`Dataset`; required): The dataset.
- **options** (`PrintProfileOptions`; optional, default `{}`): What is shown (not **output**).
  - **sections** (`Array<"summary" | "frequencies" | "missing">`; optional, default `["summary", "frequencies", "missing"]`): The parts of the profile to print.
    - `"summary"`: The statistics of each column.
    - `"frequencies"`: The categories and their counts.
    - `"missing"`: The missing values.
  - **width** (`number`; optional, default the terminal's width, else 120): The width of a line.

Returns:
- **result** (`string`): The profile.

Example:
```ts
import { formatProfile, Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
const profileText = formatProfile(dataset);
console.log(profileText);
```

## exportProfile

```ts
import { exportProfile } from "spinoml/data";
```

Gives the text `saveProfile` writes, to send or store it without a file.

Signature:
```ts
function exportProfile(dataset: Dataset, format: "csv" | "json"): string;
```

Parameters:
- **dataset** (`Dataset`; required): The dataset.
- **format** (`"csv" | "json"`; required): What to give.
  - `"csv"`: The statistics of each column (**summary**), as CSV.
  - `"json"`: The whole profile, as JSON.

Returns:
- **result** (`string`): The text.

Example:
```ts
import { exportProfile, Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
const profileText = exportProfile(dataset, "csv");
console.log(profileText);
```

## saveProfile

```ts
import { saveProfile } from "spinoml/data";
```

Writes the summary as CSV (`.csv`) or the whole profile as JSON (`.json`, a `spinoml-profile` file). Any other extension throws `OptionError`.

Signature:
```ts
function saveProfile(dataset: Dataset, file: string): Promise<string>;
```

Parameters:
- **dataset** (`Dataset`; required): The dataset.
- **file** (`string`; required): The path to write, ending with .csv or .json.

Returns:
- **result** (`Promise<string>`): The path written.

Example:
```ts
import { saveProfile, Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
const writtenPath = await saveProfile(dataset, "customers_profile.json");
console.log(writtenPath);
```
