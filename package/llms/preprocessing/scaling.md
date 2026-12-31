# Preprocessing: Scaling

Each operation is a step of a script, `script.add("<id>", { columns, …settings })`, given to a training (llms/data/scripts.md), or a function called on a dataset, `await fn(dataset, { columns, …settings })`. The settings are the same.

## scale_standard (function scaleStandard)

Standardize (z-score): Subtract the mean and divide by the standard deviation learned on training rows.

Formula: `z = (x − μ) / σ, σ population std (ddof = 0); σ = 0 → 1`.

Matches `sklearn.preprocessing.StandardScaler`.

The step learns from the data (a mean, a list of categories…). The function learns from every row: fine to explore, not to measure a model. In a `DataScript` given to a training, it learns from the training rows only.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Integer`, `Float`, `Boolean`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **withMean** (`boolean`; optional, default `true`): Subtract the mean.
- **withStd** (`boolean`; optional, default `true`): Divide by the standard deviation.

Example:
```ts
import { scaleStandard } from "spinoml/preprocessing/scaling";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await scaleStandard(rawDataset, { columns: ["age", "income"] });
console.log(newDataset.columns);
```

## scale_robust (function scaleRobust)

Robust scale: Subtract the median and divide by an inter-quantile range (robust to outliers).

Formula: `x' = (x − median) / (q_high − q_low); range 0 → 1 (type-7 quantiles)`.

Matches `sklearn.preprocessing.RobustScaler`.

The step learns from the data (a mean, a list of categories…). The function learns from every row: fine to explore, not to measure a model. In a `DataScript` given to a training, it learns from the training rows only.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Integer`, `Float`, `Boolean`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **withCentering** (`boolean`; optional, default `true`): Subtract the median.
- **withScaling** (`boolean`; optional, default `true`): Divide by the distance between the two quantiles.
- **quantileLow** (`number`; optional, default `25`): The lower quantile, in percent. A number ≥ 0 and ≤ 100.
- **quantileHigh** (`number`; optional, default `75`): The upper quantile, in percent. A number ≥ 0 and ≤ 100.

Example:
```ts
import { scaleRobust } from "spinoml/preprocessing/scaling";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await scaleRobust(rawDataset, { columns: ["income", "spending"], quantileLow: 10, quantileHigh: 90 });
console.log(newDataset.columns);
```
