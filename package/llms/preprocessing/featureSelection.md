# Preprocessing: Feature selection

Each operation is a step of a script, `script.add("<id>", { columns, …settings })`, given to a training (llms/data/scripts.md), or a function called on a dataset, `await fn(dataset, { columns, …settings })`. The settings are the same.

## drop_columns (function dropColumns)

Drop columns: Remove the selected columns.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.

Example:
```ts
import { dropColumns } from "spinoml/preprocessing/featureSelection";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await dropColumns(rawDataset, { columns: ["customer_id", "phone"] });
console.log(newDataset.columns);
```

## keep_columns (function keepColumns)

Keep columns: Keep the selected feature columns and drop the other features. Columns with a role (target, id, group, time, weight, stratify) are always kept.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.

Example:
```ts
import { keepColumns } from "spinoml/preprocessing/featureSelection";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await keepColumns(rawDataset, { columns: ["age", "income", "city", "churned"] });
console.log(newDataset.columns);
```

## correlation_filter (function correlationFilter)

Drop highly correlated features: For every pair of features with |r| above the threshold (training rows), drop one: the one LESS correlated with the target when a target exists, otherwise the later column.

Formula: `Pairs processed from the highest |r|; the target is never a candidate (role)`.

The step learns from the data (a mean, a list of categories…). The function learns from every row: fine to explore, not to measure a model. In a `DataScript` given to a training, it learns from the training rows only.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 2 or more, of type `Integer`, `Float`, `Boolean`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **threshold** (`number`; optional, default `0.95`): When two columns are more correlated than this, one of them is removed. A number ≥ 0 and ≤ 1.

Example:
```ts
import { correlationFilter } from "spinoml/preprocessing/featureSelection";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await correlationFilter(rawDataset, { columns: ["visits", "purchases", "spending"], threshold: 0.8 });
console.log(newDataset.columns);
```
