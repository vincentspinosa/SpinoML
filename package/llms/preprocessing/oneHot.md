# Preprocessing: One-hot encoding

Each operation is a step of a script, `script.add("<id>", { columns, …settings })`, given to a training (llms/data/scripts.md), or a function called on a dataset, `await fn(dataset, { columns, …settings })`. The settings are the same.

## one_hot (function oneHot)

One-hot encode: One 0/1 column per training category. Options: drop a reference category, group infrequent categories, decide what unknown and missing values become. New columns: city_Paris, city_Lyon… To rename one: `rename_column`.

Formula: `Categories sorted by code point (sklearn order)`.

Matches `sklearn.preprocessing.OneHotEncoder(drop, min_frequency, handle_unknown)`.

The step learns from the data (a mean, a list of categories…). The function learns from every row: fine to explore, not to measure a model. In a `DataScript` given to a training, it learns from the training rows only.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Categorical`, `Text`, `Boolean`, `Integer`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **drop** (`"none" | "first" | "if_binary"`; optional, default `"none"`): Whether one category gets no column. Useful for linear models, where one column would repeat the others.
  - `"none"`: One column for each category.
  - `"first"`: The first category (in alphabetical order) gets no column: it is the case where all the others are 0.
  - `"if_binary"`: The same, only for a column with exactly two categories: it gives one column instead of two.
- **minFrequency** (`number | null`; optional, default `null`): Categories seen fewer times than this in the training rows share one column, <column>_infrequent. null: each has its own. A whole number ≥ 1.
- **handleUnknown** (`"error" | "ignore" | "infrequent"`; optional, default `"error"`): What becomes of a category that the training rows did not have.
  - `"error"`: An error names the new category: a spelling mistake does not become a silent wrong answer.
  - `"ignore"`: 0 in every column.
  - `"infrequent"`: 1 in the column of the rare categories, `<column>_infrequent`, when **minFrequency** made one; else 0 in every column.
- **missing** (`"indicator" | "ignore" | "error"`; optional, default `"indicator"`): What becomes of a missing value.
  - `"indicator"`: 1 in a column of its own, `<column>_missing`, made when the training rows have missing values.
  - `"ignore"`: 0 in every column.
  - `"error"`: An error.

Example:
```ts
import { oneHot } from "spinoml/preprocessing";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await oneHot(rawDataset, { columns: ["city", "plan"], handleUnknown: "ignore" });
console.log(newDataset.columns);
```
