# Preprocessing: Outliers

Each operation is a step of a script, `script.add("<id>", { columns, …settings })`, given to a training (llms/data/scripts.md), or a function called on a dataset, `await fn(dataset, { columns, …settings })`. The settings are the same.

## outliers (function outliers)

Treat outliers: Detect values outside bounds learned on training rows and cap them, set them missing, replace them by the training median, or flag them. New columns: price_outlier (with action: "flag"). To rename one: `rename_column`.

Formula: `Bounds learned on training rows: z: |x − mean| / s > t (s: sample standard deviation, ddof 1); modified z (Iglewicz–Hoaglin): 0.6745·|x − median| / MAD > t; IQR: outside [Q1 − k·IQR, Q3 + k·IQR]; percentile: outside the training quantiles`.

To remove the rows instead, use “Remove outlier rows” (training rows only).

The step learns from the data (a mean, a list of categories…). The function learns from every row: fine to explore, not to measure a model. In a `DataScript` given to a training, it learns from the training rows only.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Integer`, `Float`, `Boolean`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **method** (`"z" | "mod_z" | "iqr" | "percentile"`; optional, default `"iqr"`): How a value is judged too far from the others.
  - `"z"`: Too many standard deviations from the mean (**zThreshold**). For columns with a bell shape.
  - `"mod_z"`: Too far from the median, measured with the median of the distances to it (**modZThreshold**). Extreme values do not move the limits.
  - `"iqr"`: Outside the whiskers of a box plot: below Q1 − 1.5 × IQR or above Q3 + 1.5 × IQR (**iqrMultiplier** is the 1.5).
  - `"percentile"`: Below the percentile **percentileLow** or above **percentileHigh**.
- **zThreshold** (`number`; optional, default `3`): Values further than this many standard deviations from the mean are outliers. A number > 0. Only when **method** is `"z"`: refused otherwise.
- **modZThreshold** (`number`; optional, default `3.5`): Values whose distance to the median, in robust units, is above this are outliers. A number > 0. Only when **method** is `"mod_z"`: refused otherwise.
- **iqrMultiplier** (`number`; optional, default `1.5`): Values further than this many times the interquartile range from the box are outliers. A number > 0. Only when **method** is `"iqr"`: refused otherwise.
- **percentileLow** (`number`; optional, default `0.01`): Values under this percentile are outliers (0.01: the lowest 1 %). A number ≥ 0 and ≤ 1. Only when **method** is `"percentile"`: refused otherwise.
- **percentileHigh** (`number`; optional, default `0.99`): Values above this percentile are outliers (0.99: the highest 1 %). A number ≥ 0 and ≤ 1. Only when **method** is `"percentile"`: refused otherwise.
- **action** (`"cap" | "set_missing" | "replace_median" | "flag"`; optional, default `"cap"`): What an outlier becomes.
  - `"cap"`: The nearest accepted value.
  - `"set_missing"`: A missing value.
  - `"replace_median"`: The median of the training rows.
  - `"flag"`: Nothing: a new column, `<column>_outlier`, says which rows are outliers.

### Differences from the reference

- z rule: The z rule divides by the sample standard deviation (ddof 1), as Iglewicz and Hoaglin; scipy.stats.zscore uses the population one (ddof 0) by default, so its z values are larger by √(n / (n − 1)).

Example:
```ts
import { outliers } from "spinoml/preprocessing/outliers";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await outliers(rawDataset, { columns: ["income", "spending"], method: "iqr", action: "cap" });
console.log(newDataset.columns);
```

## outliers_remove_rows (function outliersRemoveRows)

Remove outlier rows: Remove the training rows where any selected column is outside the bounds learned on training rows (validation and test rows are kept).

Formula: `Bounds learned on training rows: z: |x − mean| / s > t (s: sample standard deviation, ddof 1); modified z (Iglewicz–Hoaglin): 0.6745·|x − median| / MAD > t; IQR: outside [Q1 − k·IQR, Q3 + k·IQR]; percentile: outside the training quantiles`.

Training-only: skipped when the fitted pipeline is applied to new data (prediction keeps every row).

The step learns from the data (a mean, a list of categories…). The function learns from every row: fine to explore, not to measure a model. In a `DataScript` given to a training, it learns from the training rows only.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Integer`, `Float`, `Boolean`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **method** (`"z" | "mod_z" | "iqr" | "percentile"`; optional, default `"iqr"`): How a value is judged too far from the others.
  - `"z"`: Too many standard deviations from the mean (**zThreshold**). For columns with a bell shape.
  - `"mod_z"`: Too far from the median, measured with the median of the distances to it (**modZThreshold**). Extreme values do not move the limits.
  - `"iqr"`: Outside the whiskers of a box plot: below Q1 − 1.5 × IQR or above Q3 + 1.5 × IQR (**iqrMultiplier** is the 1.5).
  - `"percentile"`: Below the percentile **percentileLow** or above **percentileHigh**.
- **zThreshold** (`number`; optional, default `3`): Values further than this many standard deviations from the mean are outliers. A number > 0. Only when **method** is `"z"`: refused otherwise.
- **modZThreshold** (`number`; optional, default `3.5`): Values whose distance to the median, in robust units, is above this are outliers. A number > 0. Only when **method** is `"mod_z"`: refused otherwise.
- **iqrMultiplier** (`number`; optional, default `1.5`): Values further than this many times the interquartile range from the box are outliers. A number > 0. Only when **method** is `"iqr"`: refused otherwise.
- **percentileLow** (`number`; optional, default `0.01`): Values under this percentile are outliers (0.01: the lowest 1 %). A number ≥ 0 and ≤ 1. Only when **method** is `"percentile"`: refused otherwise.
- **percentileHigh** (`number`; optional, default `0.99`): Values above this percentile are outliers (0.99: the highest 1 %). A number ≥ 0 and ≤ 1. Only when **method** is `"percentile"`: refused otherwise.

### Differences from the reference

- z rule: The z rule divides by the sample standard deviation (ddof 1), as Iglewicz and Hoaglin; scipy.stats.zscore uses the population one (ddof 0) by default, so its z values are larger by √(n / (n − 1)).

Example:
```ts
import { outliersRemoveRows } from "spinoml/preprocessing/outliers";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await outliersRemoveRows(rawDataset, { columns: ["spending"], method: "z", zThreshold: 3 });
console.log(newDataset.nRows);
```
