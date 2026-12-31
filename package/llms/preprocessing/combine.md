# Preprocessing: Combine datasets

Each operation is a step of a script, `script.add("<id>", { columns, …settings })`, given to a training (llms/data/scripts.md), or a function called on a dataset, `await fn(dataset, { columns, …settings })`. The settings are the same.

## concat_rows (function concatRows)

Stack datasets (rows): Append the rows of other datasets, matching columns by NAME (never by position): keep all columns (union, missing where absent) or only the shared ones (intersection). Optionally add a column naming each row's source.

Matches `pandas.concat([...], join="outer" | "inner")`.

Settings:
- **others** (`Dataset[]`; optional): The datasets whose rows are added below. A list of `Dataset`, for the function. In a script, **inputs** names the datasets instead.
- **columns** (`"union" | "intersection"`; optional, default `"union"`): Which columns stay, when the datasets do not have the same ones. A list of names, or a choice by rules: see llms/preprocessing.md.
  - `"union"`: Every column; missing where a dataset does not have it.
  - `"intersection"`: Only the columns that all the datasets have.
- **sourceColumn** (`string | null`; optional, default `null`): The name of a new column that says which dataset each row comes from. null: no such column.

Example:
```ts
import { concatRows } from "spinoml/preprocessing/combine";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const otherDataset = await Dataset.load("customers_2027.csv");
const newDataset = await concatRows(rawDataset, { others: [otherDataset], sourceColumn: "file" });
console.log(newDataset.nRows);
```

## join (function join)

Join with another dataset: Add the columns of another dataset to the rows with the same key. By default (how: "left") the rows of this dataset all stay, and those found only in the other one are left out: how: "full" keeps the rows of both, "inner" only those found in both. A key that appears twice in the other dataset gives two rows.

Matches `pandas.merge(how, left_on, right_on, validate, indicator) — semi/anti as isin filters`.

A missing key matches nothing, as in SQL (pandas.merge matches missing keys with each other). Row order: this dataset's rows in order (each followed by its matches), then unmatched rows of the other dataset (full); a right join follows the other dataset's order. pandas sorts the keys of a full join. After a split, a join may not add or repeat rows (use left / inner / semi / anti with a many-to-one key).

Settings:
- **other** (`Dataset`; optional): The dataset to join. A `Dataset`, for the function. In a script, **inputs** names the datasets instead.
- **how** (`"inner" | "left" | "right" | "full" | "semi" | "anti" | "cross"`; optional, default `"left"`): Which rows stay.
  - `"inner"`: The rows found in both datasets.
  - `"left"`: Every row of this dataset, with the columns of the other one when it has the key.
  - `"right"`: Every row of the other dataset, with the columns of this one when it has the key.
  - `"full"`: Every row of both datasets.
  - `"semi"`: The rows of this dataset that have a match. No column is added.
  - `"anti"`: The rows of this dataset that have no match. No column is added.
  - `"cross"`: Every pair of rows: no key is used.
- **leftKeys** (`string[]`; optional, default `[]`): The columns of this dataset that hold the key. A list of texts.
- **rightKeys** (`string[]`; optional, default `[]`): The columns of the other dataset that hold the key, in the same order. A list of texts.
- **validate** (`"none" | "one_to_one" | "one_to_many" | "many_to_one" | "many_to_many"`; optional, default `"none"`): Refuse the join when a key appears several times where it should not.
  - `"none"`: No check.
  - `"one_to_one"`: Each key is unique in both datasets.
  - `"one_to_many"`: Each key is unique in this dataset.
  - `"many_to_one"`: Each key is unique in the other dataset: the join can't repeat a row.
  - `"many_to_many"`: No check; it only says that repeated keys are expected.
- **suffix** (`string`; optional, default `"_right"`): Added to the name of a column of the other dataset when this one has the same name.

### Differences from the reference

- Key of right-only rows: With different key names, a row that only the other dataset has fills this dataset's key columns with its key; pandas.merge leaves them missing. pandas also sorts the keys of a full join; SpinoML keeps this dataset's order, then the other's unmatched rows.

Example:
```ts
import { join } from "spinoml/preprocessing/combine";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const otherDataset = await Dataset.load("orders.csv");
const newDataset = await join(rawDataset, { other: otherDataset, how: "left", leftKeys: ["customer_id"], rightKeys: ["customer_id"] });
console.log(newDataset.columns);
```
