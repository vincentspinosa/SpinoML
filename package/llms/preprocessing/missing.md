# Preprocessing: Missing values

Each operation is a step of a script, `script.add("<id>", { columns, …settings })`, given to a training (llms/data/scripts.md), or a function called on a dataset, `await fn(dataset, { columns, …settings })`. The settings are the same.

## impute_simple (function imputeSimple)

Impute missing values: Replace missing values by a statistic learned on training rows, or by a constant.

Formula: `mean / median (numeric), most frequent (ties → smallest), constant`.

Matches `sklearn.impute.SimpleImputer`.

An all-missing column cannot use a statistic: use constant or drop it.

The step learns from the data (a mean, a list of categories…). The function learns from every row: fine to explore, not to measure a model. In a `DataScript` given to a training, it learns from the training rows only.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **strategy** (`"mean" | "median" | "most_frequent" | "constant"`; optional, default `"mean"`): What fills the gaps.
  - `"mean"`: The mean of the column (numbers only).
  - `"median"`: The median of the column (numbers only): less sensitive to extreme values than the mean.
  - `"most_frequent"`: The value seen most often; it works for numbers and for categories.
  - `"constant"`: The value you give in **fillValue**.
- **fillValue** (`string`; optional, default `"0"`): The value that fills the gaps, as a text. In a column of numbers, it is read as a number. Only when **strategy** is `"constant"`: refused otherwise.
- **addIndicator** (`boolean`; optional, default `false`): Also add a 0/1 column that says where the values were missing, <column>_missing.

Example:
```ts
import { imputeSimple } from "spinoml/preprocessing/missing";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await imputeSimple(rawDataset, { columns: ["income"], strategy: "median", addIndicator: true });
console.log(newDataset.columns);
```

## impute_knn (function imputeKnn)

KNN imputation: Fill each missing value with the (weighted) mean of the k most similar training rows that have the value, using a NaN-aware Euclidean distance over the selected columns.

Formula: `d(x, y) = √(p / n_common · Σ_common (x − y)²); no donor → training column mean`.

Matches `sklearn.impute.KNNImputer(n_neighbors, weights, metric='nan_euclidean')`.

The fitted pipeline stores the training rows of the selected columns (needed for new data).

The step learns from the data (a mean, a list of categories…). The function learns from every row: fine to explore, not to measure a model. In a `DataScript` given to a training, it learns from the training rows only.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Integer`, `Float`, `Boolean`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **k** (`number`; optional, default `5`): Number of similar rows whose values are averaged. A whole number ≥ 1.
- **weights** (`"uniform" | "distance"`; optional, default `"uniform"`): How much each of the similar rows counts.
  - `"uniform"`: Each of the **k** rows counts the same.
  - `"distance"`: A closer row counts more: its weight is 1 / distance.

### Differences from the reference

- Distances: Neighbours are ranked by the exact distance, ties in row order. scikit-learn ranks by rounded distances, so two donors at the same decimal distance can be ranked the other way round.

Example:
```ts
import { imputeKnn } from "spinoml/preprocessing/missing";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await imputeKnn(rawDataset, { columns: ["income", "visits", "spending"], k: 5 });
console.log(newDataset.columns);
```

## impute_group (function imputeGroup)

Group-wise imputation: Fill missing values with the training mean, median or most frequent value of the row's group (e.g. per site); groups unseen in training use the overall training value.

Matches `df.groupby(g)[c].transform('mean') learned on training rows`.

The step learns from the data (a mean, a list of categories…). The function learns from every row: fine to explore, not to measure a model. In a `DataScript` given to a training, it learns from the training rows only.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Integer`, `Float`, `Categorical`, `Text`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **groupBy** (`string | number | null`; optional, default `null`): The column that makes the groups. The name of a column, or its number from 0. `null` is accepted.
- **strategy** (`"mean" | "median" | "most_frequent"`; optional, default `"mean"`): What fills the gaps of a group.
  - `"mean"`: The mean of the group (numbers only).
  - `"median"`: The median of the group (numbers only).
  - `"most_frequent"`: The value seen most often in the group.

Example:
```ts
import { imputeGroup } from "spinoml/preprocessing/missing";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await imputeGroup(rawDataset, { columns: ["income"], groupBy: "city", strategy: "median" });
console.log(newDataset.columns);
```

## missing_indicator (function missingIndicator)

Missing-value indicator: Add a 0/1 column marking where each selected column is missing. New columns: age_missing. To rename one: `rename_column`.

Matches `sklearn.impute.MissingIndicator(features='all')`.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.

Example:
```ts
import { missingIndicator } from "spinoml/preprocessing/missing";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await missingIndicator(rawDataset, { columns: ["phone", "referral"] });
console.log(newDataset.columns);
```

## fill_forward (function fillForward)

Forward fill: Fill each missing value with the previous observed value, in the current row order (sort first), optionally within groups.

Matches `pandas.DataFrame.ffill(limit) / groupby().ffill`.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **limit** (`number | null`; optional, default `null`): The most missing values filled in a row. null: no limit. A whole number ≥ 1.
- **groupBy** (`string | number | null`; optional, default `null`): Fill inside each group of this column only. The name of a column, or its number from 0. `null` is accepted.

Example:
```ts
import { fillForward } from "spinoml/preprocessing/missing";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("sales.csv");
const newDataset = await fillForward(rawDataset, { columns: ["sales"], limit: 3 });
console.log(newDataset.columns);
```

## interpolate_linear (function interpolateLinear)

Interpolation: Fill interior gaps between neighbours: linearly (spaced by an order column, or by row position), with the nearest neighbour (the earlier one at equal distance), or with the previous value (pad). Ends stay missing.

Matches `pandas.Series.interpolate(method="values" | "linear" | "nearest", limit_area="inside") / ffill(limit_area="inside")`.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Integer`, `Float`, `Boolean`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **method** (`"linear" | "nearest" | "pad"`; optional, default `"linear"`): What fills a gap between two values.
  - `"linear"`: On the straight line between the two neighbours.
  - `"nearest"`: The value of the closest neighbour (the earlier one at equal distance).
  - `"pad"`: The previous value.
- **orderBy** (`string | number | null`; optional, default `null`): A column of numbers or dates that gives the distance between the rows. The rows must be sorted by it. null: the rows are at equal distances. The name of a column, or its number from 0.

Example:
```ts
import { interpolateLinear } from "spinoml/preprocessing/missing";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("sales.csv");
const newDataset = await interpolateLinear(rawDataset, { columns: ["sales", "orders"], orderBy: "day" });
console.log(newDataset.columns);
```

## drop_rows_missing (function dropRowsMissing)

Drop rows with missing values: Remove rows whose selected columns are missing: any, all, or more than a threshold. No column given: every column is looked at.

Matches `pandas.DataFrame.dropna(how, thresh, subset)`.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more. Without it: every column. A list of names, or a choice by rules: see llms/preprocessing.md.
- **how** (`"any" | "all" | "threshold"`; optional, default `"any"`): Which rows are removed.
  - `"any"`: Rows with at least one missing value.
  - `"all"`: Rows where every selected column is missing.
  - `"threshold"`: Rows with more missing values than **maxMissing**.
- **maxMissing** (`number`; optional, default `1`): The most missing values a row can have and stay. A whole number ≥ 0. Only when **how** is `"threshold"`: refused otherwise.

Example:
```ts
import { dropRowsMissing } from "spinoml/preprocessing/missing";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await dropRowsMissing(rawDataset, { columns: ["phone"], how: "any" });
console.log(newDataset.nRows);
```
