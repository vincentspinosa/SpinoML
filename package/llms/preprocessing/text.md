# Preprocessing: Text

Each operation is a step of a script, `script.add("<id>", { columns, …settings })`, given to a training (llms/data/scripts.md), or a function called on a dataset, `await fn(dataset, { columns, …settings })`. The settings are the same.

## text_match (function textMatch)

Text match (0/1): New true/false column: the text equals a value, is in a list, starts / ends with, contains, or matches a regular expression. New columns: name_match. To rename one: `rename_column`.

Missing text → missing result.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Categorical`, `Text`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **mode** (`"equals" | "in_list" | "prefix" | "suffix" | "contains" | "regex"`; optional, default `"contains"`): What is looked for in the text.
  - `"equals"`: The whole text is **value**.
  - `"in_list"`: The whole text is one of **values**.
  - `"prefix"`: The text starts with **value**.
  - `"suffix"`: The text ends with **value**.
  - `"contains"`: **value** is somewhere in the text.
  - `"regex"`: The regular expression in **value** finds something in the text.
- **value** (`string`; optional, default `""`): The text to look for (every mode but in_list). Only when **mode** is `"equals"` or `"prefix"` or `"suffix"` or `"contains"` or `"regex"`: refused otherwise.
- **values** (`string[]`; optional, default `[]`): The texts to look for (mode in_list). A list of texts. Only when **mode** is `"in_list"`: refused otherwise.
- **caseSensitive** (`boolean`; optional, default `false`): Paris and paris are different.

Example:
```ts
import { textMatch } from "spinoml/preprocessing/text";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await textMatch(rawDataset, { columns: ["comment"], mode: "contains", value: "refund" });
console.log(newDataset.columns);
```

## text_length (function textLength)

Text length: Number of characters (Unicode code points) of each value. New columns: name_length. To rename one: `rename_column`.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Categorical`, `Text`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.

Example:
```ts
import { textLength } from "spinoml/preprocessing/text";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await textLength(rawDataset, { columns: ["comment"] });
console.log(newDataset.columns);
```

## text_extract (function textExtract)

Extract with a regular expression: Keep the first match of a regular expression (or one of its groups). No match → missing. New columns: name_extract. To rename one: `rename_column`.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Categorical`, `Text`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **pattern** (`string`; optional, default `"(\\d+)"`): A regular expression. The part between parentheses is kept: (\d+) takes the first number.
- **group** (`number`; optional, default `1`): Which part between parentheses to keep, from 1. 0: everything the expression finds. A whole number ≥ 0.

Example:
```ts
import { textExtract } from "spinoml/preprocessing/text";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await textExtract(rawDataset, { columns: ["email"], pattern: "@(.+)$" });
console.log(newDataset.columns);
```

## text_case (function textCase)

Trim / change case: Trim whitespace (both ends, start or end), lower case, upper case, title case (each word starts upper case), capitalize (first character upper case, the rest lower case) or swap case (locale-independent).

Matches `pandas Series.str.strip / lstrip / rstrip / lower / upper / title / capitalize / swapcase`.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Categorical`, `Text`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **mode** (`"trim" | "lstrip" | "rstrip" | "lower" | "upper" | "title" | "capitalize" | "swapcase"`; optional, default `"trim"`): What is changed.
  - `"trim"`: Removes the spaces before and after the text.
  - `"lstrip"`: Removes the spaces before the text.
  - `"rstrip"`: Removes the spaces after the text.
  - `"lower"`: Small letters: `new york`.
  - `"upper"`: Capital letters: `NEW YORK`.
  - `"title"`: A capital at the start of each word: `New York`.
  - `"capitalize"`: A capital at the start of the text only: `New york`.
  - `"swapcase"`: Small letters become capitals, and capitals small letters.

Example:
```ts
import { textCase } from "spinoml/preprocessing/text";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await textCase(rawDataset, { columns: ["city"], mode: "upper" });
console.log(newDataset.columns);
```

## text_replace (function textReplace)

Replace text: Replace every occurrence of a literal text or regular expression.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Categorical`, `Text`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **find** (`string`; optional, default `""`): The text to replace.
- **replaceWith** (`string`; optional, default `""`): What replaces it (empty: it is removed).
- **regex** (`boolean`; optional, default `false`): find is a regular expression.

Example:
```ts
import { textReplace } from "spinoml/preprocessing/text";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await textReplace(rawDataset, { columns: ["plan"], find: "premium", replaceWith: "gold" });
console.log(newDataset.columns);
```

## text_concat (function textConcat)

Concatenate text columns: Join the selected columns into one text column with a separator. A missing input gives a missing result unless skipMissing.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 2 or more. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **separator** (`string`; optional, default `" "`): What is written between two texts.
- **name** (`string`; optional, default `"combined"`): The name of the new column.
- **skipMissing** (`boolean`; optional, default `false`): Leave the missing texts out. Without it, one missing text makes the whole result missing.

Example:
```ts
import { textConcat } from "spinoml/preprocessing/text";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await textConcat(rawDataset, { columns: ["city", "plan"], separator: " / ", name: "city_and_plan" });
console.log(newDataset.columns);
```

## text_count (function textCount)

Count occurrences: New column: the number of non-overlapping occurrences of a text (or regular expression) in each value. New columns: name_count. To rename one: `rename_column`.

Matches `pandas Series.str.count(pattern)`.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Categorical`, `Text`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **pattern** (`string`; optional, default `""`): The text to count.
- **regex** (`boolean`; optional, default `false`): pattern is a regular expression.

Example:
```ts
import { textCount } from "spinoml/preprocessing/text";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await textCount(rawDataset, { columns: ["comment"], pattern: "!" });
console.log(newDataset.columns);
```
