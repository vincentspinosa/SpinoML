# Preprocessing: New column from a formula

Each operation is a step of a script, `script.add("<id>", { columns, …settings })`, given to a training (llms/data/scripts.md), or a function called on a dataset, `await fn(dataset, { columns, …settings })`. The settings are the same.

## expression (function expression)

New column from a formula: Compute a numeric column from an allow-listed formula over [column] references (evaluated in Wasm; a result that is not a finite number becomes missing): arithmetic, comparisons, and / or / not, if(cond, a, b) or cond ? a : b, mod / %, floor, ceil, trunc, sign, round(x, decimals), atan2, hypot, rowmean / rowsum / rowstd / rowmin / rowmax / rowcount(…), ismissing([col]), and [text column] == "value".

The functions: abs, sqrt, cbrt, exp, log, log10, log1p, log2, sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, asinh, acosh, atanh, gamma, factorial, erf, clip, round, min, max, floor, ceil, sign, trunc, mod, atan2, hypot, if, ismissing, rowmean, rowsum, rowstd, rowmin, rowmax, rowcount. A formula works row by row. After == or !=, a text goes between quotes, and so do a day, a day with a time, yes or no, and a whole number of more than 15 digits: [city] == "Paris", [day] == "2024-12-31", [when] == "2024-12-31T18:30:00", [paid] == "yes", [user] == "1234567890123456789". Referencing the target in a feature is flagged by the leakage check.

Settings:
- **formula** (`string`; optional, default `""`): The formula, with the columns between brackets: [price] * [quantity].
- **name** (`string`; optional, default `"new_feature"`): The name of the new column.

Example:
```ts
import { expression } from "spinoml/preprocessing";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await expression(rawDataset, { formula: "[income] / 12", name: "monthly_income" });
console.log(newDataset.columns);
```
