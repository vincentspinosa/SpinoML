# Preprocessing: Reshape

Each operation is a step of a script, `script.add("<id>", { columns, …settings })`, given to a training (llms/data/scripts.md), or a function called on a dataset, `await fn(dataset, { columns, …settings })`. The settings are the same.

## group_by (function groupBy)

Group and aggregate: One row per combination of the key columns (in their order of appearance), with aggregates of the selected columns: count, sum, mean, median, min, max, std, var, first, last, nunique, quantile, mode. Rows with a missing key are dropped (reported). New columns: price_mean, price_sum… (and the key columns). To rename one: `rename_column`.

Matches `pandas.DataFrame.groupby(keys, sort=False).agg(...)`.

Mixes rows: place it before the split.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **keys** (`Array<string | number>`; optional, default `[]`): The columns that make the groups. A list of columns: names, or numbers from 0.
- **aggregations** (`string[]`; optional, default `["mean"]`): What is computed for each selected column. A list of texts.
  - `"mean"`: The mean.
  - `"median"`: The median: half of the values are below it.
  - `"sum"`: The sum.
  - `"min"`: The smallest value.
  - `"max"`: The largest value.
  - `"std"`: The sample standard deviation (divided by n − 1); missing with fewer than 2 values.
  - `"var"`: The sample variance (divided by n − 1); missing with fewer than 2 values.
  - `"count"`: The number of values that are not missing.
  - `"first"`: The first value that is not missing, in the order of the rows.
  - `"last"`: The last value that is not missing, in the order of the rows.
  - `"nunique"`: The number of different values.
  - `"mode"`: The most frequent value.
  - `"quantile"`: The quantile of level **q**.
- **q** (`number`; optional, default `0.5`): The level of the quantile (0.5: the median). A number ≥ 0 and ≤ 1.

Example:
```ts
import { groupBy } from "spinoml/preprocessing";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await groupBy(rawDataset, { keys: ["city"], columns: ["income", "spending"], aggregations: ["mean", "max"] });
console.log(newDataset.rows({ start: 0, stop: 3 }));
```
