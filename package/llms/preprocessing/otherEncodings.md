# Preprocessing: Other encodings

Each operation is a step of a script, `script.add("<id>", { columns, …settings })`, given to a training (llms/data/scripts.md), or a function called on a dataset, `await fn(dataset, { columns, …settings })`. The settings are the same.

## encode_ordinal (function encodeOrdinal)

Ordinal encode: Replace each category by its position 0, 1, 2… in a chosen order: code-point order, first appearance in training, or a custom order (e.g. low < medium < high). A target needs no encoding: the models learn its classes as they are written.

Matches `sklearn.preprocessing.OrdinalEncoder(categories, handle_unknown)`.

The step learns from the data (a mean, a list of categories…). The function learns from every row: fine to explore, not to measure a model. In a `DataScript` given to a training, it learns from the training rows only.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Categorical`, `Text`, `Boolean`, `Integer`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **order** (`"lexical" | "appearance" | "custom"`; optional, default `"lexical"`): The order of the categories: it gives the numbers 0, 1, 2….
  - `"lexical"`: In alphabetical order.
  - `"appearance"`: In the order of the training rows.
  - `"custom"`: In the order you give in **categories**.
- **categories** (`string[]`; optional, default `[]`): The categories, from the lowest to the highest. A list of texts. Only when **order** is `"custom"`: refused otherwise.
- **handleUnknown** (`"error" | "missing"`; optional, default `"error"`): What becomes of a category that the training rows did not have.
  - `"error"`: An error names the new category.
  - `"missing"`: The value becomes missing.

Example:
```ts
import { encodeOrdinal } from "spinoml/preprocessing/otherEncodings";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await encodeOrdinal(rawDataset, { columns: ["plan"], order: "custom", categories: ["basic", "family", "premium"] });
console.log(newDataset.columns);
```

## rare_group (function rareGroup)

Group rare categories: Replace categories rarer than a threshold in training (and unseen ones) by a single label.

Use before one-hot to limit the number of columns.

The step learns from the data (a mean, a list of categories…). The function learns from every row: fine to explore, not to measure a model. In a `DataScript` given to a training, it learns from the training rows only.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Categorical`, `Text`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **minCount** (`number`; optional, default `10`): Categories seen fewer times than this in the training rows are grouped. A whole number ≥ 1.
- **label** (`string`; optional, default `"Other"`): The name of the group.

Example:
```ts
import { rareGroup } from "spinoml/preprocessing/otherEncodings";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await rareGroup(rawDataset, { columns: ["city"], minCount: 50, label: "Other" });
console.log(newDataset.columns);
```

## recode (function recode)

Recode / merge categories: Rename or merge categories: { Fr: "France", FR: "France" }. Values that are not in the mapping are kept.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Categorical`, `Text`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **mapping** (`Record<string, string> | string[]`; optional, default `[]`): The new name of each value: `{ Fr: "France", FR: "France" }`. A list of texts.

Example:
```ts
import { recode } from "spinoml/preprocessing/otherEncodings";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await recode(rawDataset, { columns: ["plan"], mapping: { basic: "standard", family: "standard" } });
console.log(newDataset.columns);
```

## target_encode (function targetEncode)

Target encode: Replace each category by the average of the target for that category (for two classes, the share of the positive one). A training row gets an average computed without its own part of the data, so it never sees its own answer: two training rows of the same category can have different values. New rows of a category all get the same value.

Formula: `auto: λ = σ²·n_c / (σ²·n_c + SS_c / n_c), enc = λ·ȳ_c + (1 − λ)·ȳ; m: (Σy + m·ȳ)/(n_c + m); unknown → ȳ`.

Matches `sklearn.preprocessing.TargetEncoder(smooth, cv, shuffle, random_state)`.

Fold assignment uses SpinoML's seeded stream (same scheme as KFold, different shuffle than numpy).

The step learns from the data (a mean, a list of categories…). The function learns from every row: fine to explore, not to measure a model. In a `DataScript` given to a training, it learns from the training rows only.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Categorical`, `Text`, `Boolean`, `Integer`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **smooth** (`number | null`; optional, default `null`): How much a rare category is pulled towards the average of all the rows. null: chosen from the data. A number ≥ 0.
- **folds** (`number`; optional, default `5`): Number of parts used to encode the training rows: each part is encoded with the others. A whole number ≥ 2 and ≤ 20.
- **seed** (`string | number | bigint`; optional, default `"0"`): The same seed gives the same result again. Digits only: a text such as `"42"`, a whole number or a bigint.

Example:
```ts
import { targetEncode } from "spinoml/preprocessing/otherEncodings";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv", { target: "churned" });
const newDataset = await targetEncode(rawDataset, { columns: ["city"], folds: 5 });
console.log(newDataset.columns);
```
