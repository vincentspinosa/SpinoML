# Preprocessing: Class imbalance

Each operation is a step of a script, `script.add("<id>", { columns, …settings })`, given to a training (llms/data/scripts.md), or a function called on a dataset, `await fn(dataset, { columns, …settings })`. The settings are the same.

## smote (function smote)

SMOTE over-sampling: Create synthetic training rows for the smaller classes by interpolating between a row and one of its k nearest same-class neighbours (selected numeric columns). Rows with a missing cell in the selected columns are not used to make synthetic rows. Other columns of synthetic rows are missing; the target is the class.

Formula: `x_new = x_i + u·(x_nn − x_i), u ~ U[0, 1)`.

Matches `imblearn.over_sampling.SMOTE(k_neighbors, sampling_strategy)`.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Integer`, `Float`, `Boolean`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **ratio** (`number`; optional, default `1`): The size of each smaller class after the step, as a share of the largest one. 1: all the same size. A number > 0 and ≤ 1.
- **k** (`number`; optional, default `5`): How many of the nearest rows of the same answer a new row can be made from (fewer when the class has fewer rows). A whole number ≥ 1.
- **seed** (`string | number | bigint`; optional, default `"0"`): The same seed gives the same result again. Digits only: a text such as `"42"`, a whole number or a bigint.

Example:
```ts
import { smote } from "spinoml/preprocessing";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv", { target: "churned" });
const newDataset = await smote(rawDataset, { columns: ["age", "visits", "purchases"], k: 5 });
console.log(newDataset.nRows);
```
