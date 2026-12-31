# Preprocessing: Transform

Each operation is a step of a script, `script.add("<id>", { columns, …settings })`, given to a training (llms/data/scripts.md), or a function called on a dataset, `await fn(dataset, { columns, …settings })`. The settings are the same.

## log (function log)

Logarithm: Logarithm of x + shift (natural, base 2 or base 10), or log(1 + x). Non-positive arguments become missing.

Formula: `y = log_b(x + shift); log1p: y = ln(1 + x)`.

Matches `numpy.log / log2 / log10 / log1p`.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Integer`, `Float`, `Boolean`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **base** (`"e" | "2" | "10" | "log1p"`; optional, default `"e"`): Which logarithm.
  - `"e"`: Natural logarithm, ln(x + shift).
  - `"2"`: Base-2 logarithm.
  - `"10"`: Base-10 logarithm.
  - `"log1p"`: ln(1 + x): it accepts 0. **shift** is ignored.
- **shift** (`number`; optional, default `0`): Added to the value before the logarithm. A number. Only when **base** is `"e"` or `"2"` or `"10"`: refused otherwise.

Example:
```ts
import { log } from "spinoml/preprocessing/transform";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await log(rawDataset, { columns: ["income"], base: "10" });
console.log(newDataset.columns);
```

## yeo_johnson (function yeoJohnson)

Yeo-Johnson transform: Power transform towards normality; λ by maximum likelihood on training rows (or fixed), optionally standardized.

Formula: `Yeo-Johnson (2000) piecewise power, defined for all real x`.

Matches `sklearn.preprocessing.PowerTransformer(method="yeo-johnson")`.

The step learns from the data (a mean, a list of categories…). The function learns from every row: fine to explore, not to measure a model. In a `DataScript` given to a training, it learns from the training rows only.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Integer`, `Float`, `Boolean`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **lambda** (`number | null`; optional, default `null`): The power. null: the best one for the training rows. A number.
- **standardize** (`boolean`; optional, default `true`): Then scale to a mean of 0 and a standard deviation of 1.

Example:
```ts
import { yeoJohnson } from "spinoml/preprocessing/transform";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await yeoJohnson(rawDataset, { columns: ["income", "spending"] });
console.log(newDataset.columns);
```

## binning (function binning)

Bin values: Discretize into bins: equal width, equal frequency (quantile) or explicit edges, learned on training rows. Output the bin number or one 0/1 column per bin.

Formula: `Duplicate quantile edges are removed (fewer bins, reported); a constant column → one bin`.

Matches `sklearn.preprocessing.KBinsDiscretizer`.

The step learns from the data (a mean, a list of categories…). The function learns from every row: fine to explore, not to measure a model. In a `DataScript` given to a training, it learns from the training rows only.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Integer`, `Float`, `Boolean`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **strategy** (`"uniform" | "quantile" | "explicit"`; optional, default `"quantile"`): How the bins are cut.
  - `"uniform"`: Bins of the same width.
  - `"quantile"`: Bins with about the same number of training rows.
  - `"explicit"`: The limits you give in **edges**.
- **nBins** (`number`; optional, default `5`): Number of bins. A whole number ≥ 2 and ≤ 1000. Only when **strategy** is `"uniform"` or `"quantile"`: refused otherwise.
- **edges** (`number[]`; optional, default `[]`): The limits between the bins, from the smallest to the largest: [18, 65] makes three bins. A list of numbers. Only when **strategy** is `"explicit"`: refused otherwise.
- **output** (`"ordinal" | "onehot"`; optional, default `"ordinal"`): What the step gives.
  - `"ordinal"`: One column with the number of the bin: 0, 1, 2….
  - `"onehot"`: One 0/1 column for each bin.

### Differences from the reference

- Quantile edges: Quantile edges are taken at the exact levels e / n and only repeated edges are removed. scikit-learn's percentile levels carry rounding noise, and it drops bins narrower than 1e-8 in absolute terms, which merges every bin of data measured on a 1e-9 scale. Uniform edges and the bin assignment (searchsorted, right) are scikit-learn's.

Example:
```ts
import { binning } from "spinoml/preprocessing/transform";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await binning(rawDataset, { columns: ["age"], strategy: "explicit", edges: [30, 45, 60] });
console.log(newDataset.columns);
```

## cast (function cast)

Change type: Convert columns to another type. Values that cannot convert become missing and are counted (or the step fails if not allowed).

Integer accepts exact integers only: 1.5 is a failure, not a truncation.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **to** (`"Float" | "Integer" | "Boolean" | "Categorical" | "Text"`; optional, default `"Float"`): The new type.
  - `"Float"`: Decimal numbers.
  - `"Integer"`: Whole numbers: 1.5 can't be converted, it is not cut to 1.
  - `"Boolean"`: true or false.
  - `"Categorical"`: Categories: a text that repeats, such as a city.
  - `"Text"`: Free text.
- **failuresToMissing** (`boolean`; optional, default `false`): What happens to a value that can't be converted: true, it becomes missing; false, the step fails and names it.

Example:
```ts
import { cast } from "spinoml/preprocessing/transform";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await cast(rawDataset, { columns: ["zip_code"], to: "Categorical" });
console.log(newDataset.columns);
```

## rename_column (function renameColumn)

Rename a column: Give one column a new (unique) name.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **newName** (`string`; optional, default `""`): The new name of the column.

Example:
```ts
import { renameColumn } from "spinoml/preprocessing/transform";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await renameColumn(rawDataset, { columns: ["income"], newName: "yearly_income" });
console.log(newDataset.columns);
```

## add_row_index (function addRowIndex)

Add a row number: New integer column with the current row position (0- or 1-based).

Settings:
- **name** (`string`; optional, default `"row_number"`): The name of the new column.
- **start** (`number`; optional, default `0`): The number of the first row. A whole number ≥ 0 and ≤ 1.

Example:
```ts
import { addRowIndex } from "spinoml/preprocessing/transform";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await addRowIndex(rawDataset, { name: "row_number", start: 1 });
console.log(newDataset.columns);
```

## polynomial_features (function polynomialFeatures)

Polynomial and interaction features: Add products of the selected columns up to a degree (x², x·y, x²·y…), or only interactions between different columns.

Formula: `Terms in scikit-learn order; originals kept; a term is missing if one of its inputs is missing`.

Matches `sklearn.preprocessing.PolynomialFeatures(degree, interaction_only, include_bias=False)`.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Integer`, `Float`, `Boolean`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **degree** (`number`; optional, default `2`): The highest power: 2 adds the squares and the products of two columns, 3 the cubes too. A whole number ≥ 2 and ≤ 5.
- **interactionOnly** (`boolean`; optional, default `false`): Only products of different columns, without squares.

Example:
```ts
import { polynomialFeatures } from "spinoml/preprocessing/transform";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await polynomialFeatures(rawDataset, { columns: ["age", "income"], degree: 2 });
console.log(newDataset.columns);
```

## group_stats (function groupStats)

Group statistics (per row): Add to every row a statistic of its group: with groupBy "size" and stat "mean", each row gets the average price of its size, not of the row itself. It is computed on the training rows only. A group never seen in training gives a missing value. New columns: price_mean_by_city. To rename one: `rename_column`.

Matches `df.groupby(g)[c].transform(stat) learned on training rows`.

The step learns from the data (a mean, a list of categories…). The function learns from every row: fine to explore, not to measure a model. In a `DataScript` given to a training, it learns from the training rows only.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Integer`, `Float`, `Boolean`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **groupBy** (`string | number | null`; optional, default `null`): The column that makes the groups. The name of a column, or its number from 0. `null` is accepted.
- **stat** (`"mean" | "median" | "sum" | "min" | "max" | "std" | "var" | "count" | "first" | "last" | "nunique" | "mode" | "quantile"`; optional, default `"mean"`): What is computed for each group. Every row then gets the value of its group.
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
- **q** (`number`; optional, default `0.5`): The level of the quantile (0.5: the median). A number ≥ 0 and ≤ 1. Only when **stat** is `"quantile"`: refused otherwise.

Example:
```ts
import { groupStats } from "spinoml/preprocessing/transform";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await groupStats(rawDataset, { columns: ["income"], groupBy: "city", stat: "mean" });
console.log(newDataset.columns);
```
