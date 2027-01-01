# Preprocessing: Row selection

Each operation is a step of a script, `script.add("<id>", { columns, …settings })`, given to a training (llms/data/scripts.md), or a function called on a dataset, `await fn(dataset, { columns, …settings })`. The settings are the same.

## filter_rows (function filterRows)

Filter rows by a condition: Keep the rows where a formula is true (non-zero), e.g. [age] >= 18 and [country] == "FR". Rows where the condition is missing are dropped by default.

In a training script, it applies to the training, validation and test rows alike (it learns nothing); at prediction it is skipped, so that every row gets its prediction. A condition on the target column gets a warning: test rows would be selected using their own outcome. After == or !=, a text goes between quotes, and so do a day, a day with a time, yes or no, and a whole number of more than 15 digits: [city] == "Paris", [day] == "2024-12-31", [when] == "2024-12-31T18:30:00", [paid] == "yes", [user] == "1234567890123456789".

Settings:
- **formula** (`string`; optional, default `""`): The rows for which this formula is true stay: [age] >= 18 and [city] == "Paris".
- **missing** (`"drop" | "keep"`; optional, default `"drop"`): What happens to a row when the condition can't be computed, because a value is missing.
  - `"drop"`: The row is removed.
  - `"keep"`: The row stays.

Example:
```ts
import { filterRows } from "spinoml/preprocessing/rowSelection";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await filterRows(rawDataset, { formula: '[age] >= 18 and [city] == "Paris"' });
console.log(newDataset.nRows);
```

## sample_rows (function sampleRows)

Sample rows: Random sample of rows (a count or a fraction), with or without replacement, reproducible from the seed.

Matches `pandas.DataFrame.sample(n | frac, replace, random_state)`.

Training-only. With replacement, repeated rows get ids like r…#2.

Settings:
- **mode** (`"fraction" | "count"`; optional, default `"fraction"`): How you say the number of rows.
  - `"fraction"`: A share of the rows, given in **fraction**.
  - `"count"`: A number of rows, given in **count**.
- **fraction** (`number`; optional, default `0.1`): Share of the rows to keep (0.1: 10 %). A number > 0. Only when **mode** is `"fraction"`: refused otherwise.
- **count** (`number`; optional, default `100`): Number of rows to keep. A whole number ≥ 1. Only when **mode** is `"count"`: refused otherwise.
- **replace** (`boolean`; optional, default `false`): The same row can be drawn several times.
- **seed** (`string | number | bigint`; optional, default `"0"`): The same seed gives the same result again. Digits only: a text such as `"42"`, a whole number or a bigint.
- **weights** (`string | number | null`; optional, default `null`): A column of numbers: a row with a larger one is drawn more often. Missing counts as 0, and a negative number is refused. The name of a column, or its number from 0. `null` is accepted.
- **stratifyBy** (`string | number | null`; optional, default `null`): Draw inside each group of this column: the count, or the fraction, is that of each group. The name of a column, or its number from 0. `null` is accepted.

### Differences from the reference

- Sample size: A fraction is turned into a count by rounding halves up (0.25 × 10 rows → 3). pandas rounds halves to even (→ 2).

Example:
```ts
import { sampleRows } from "spinoml/preprocessing/rowSelection";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await sampleRows(rawDataset, { mode: "fraction", fraction: 0.1, seed: "42" });
console.log(newDataset.nRows);
```

## drop_duplicates (function dropDuplicates)

Drop duplicate rows: Remove rows that repeat the values of the selected columns, keeping the first, the last, or none of them. No column given: every column is compared.

Matches `pandas.DataFrame.drop_duplicates(subset, keep)`.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more. Without it: every column. A list of names, or a choice by rules: see llms/preprocessing.md.
- **keep** (`"first" | "last" | "none"`; optional, default `"first"`): Which of the equal rows stays.
  - `"first"`: The first of the equal rows stays.
  - `"last"`: The last of the equal rows stays.
  - `"none"`: All the equal rows are removed.

Example:
```ts
import { dropDuplicates } from "spinoml/preprocessing/rowSelection";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await dropDuplicates(rawDataset, { columns: ["customer_id"], keep: "last" });
console.log(newDataset.nRows);
```

## sort_rows (function sortRows)

Sort rows: Stable sort by the selected columns, in the order they are given (the first one decides, the next ones separate the equal rows). Missing values last (or first); text in code-point order.

Matches `pandas.DataFrame.sort_values(kind="stable", na_position="last" | "first")`.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **descending** (`boolean | string[]`; optional, default `[]`): The columns to sort from the largest to the smallest: `true` for all of them, or their names. A list of texts.
- **naPosition** (`"last" | "first"`; optional, default `"last"`): Where missing values go.
  - `"last"`: After every other row.
  - `"first"`: Before every other row.

Example:
```ts
import { sortRows } from "spinoml/preprocessing/rowSelection";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await sortRows(rawDataset, { columns: ["city", "income"], descending: ["income"] });
console.log(newDataset.rows({ start: 0, stop: 3 }));
```
