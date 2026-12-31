`Dataset.load` reads a CSV, TSV or TXT file, `Dataset.fromBuffer` a file received as bytes, and `Dataset.fromText` a text. The three detect the format of the data the same way. Every detection can be replaced by an option.

## What is detected {#detected}

| Option of `Dataset.load` | What is detected |
|---|---|
| **encoding** | UTF-8 (with or without BOM), UTF-16 little- and big-endian (with or without BOM), Windows-1252 and ISO-8859-1 |
| **separator** | comma, semicolon, tab or pipe; Excel's `sep=` first line. Any other separator can be given |
| **header** | whether the first row holds the column names or data |
| **decimal**, **thousands** | the decimal mark (`.` or `,`) and the thousands separator |
| **missingTokens** | empty cells, and spellings such as `NA`, `NaN`, `null`, `-` and `?` |
| **dateFormat** | dates written `2024-12-31`. Written another way, they stay texts, and `dataset.warnings` gives the option that reads them |
| **columns** | the type of each column: integer, decimal, boolean, category, text, date, or date and time |

The other options (quote and escape characters, rows to skip, comment lines…) are described in [Dataset.load](#/docs/data/Dataset/load).

```ts
import { Dataset } from "spinoml";

const dataset = await Dataset.load("customers_semicolon.csv", {
  decimal: ",",
  columns: [{ name: "zip_code", type: "Categorical" }],
  target: "churned",
});
console.log(dataset.columns);
console.log(dataset.scan);
```

`dataset.columns` gives the type, the role and the missing values of each column. `dataset.scan` says what was detected and decided.

## What to check {#findings}

- A column of numbers that are not quantities, such as a postal code or a category written `1`, `2`, `3`. Give its type: `{ name: "zip_code", type: "Categorical" }`.
- An identifier. SpinoML gives the role `id` to a column that looks like one, and a training leaves it out. Correct the roles with **idColumn** or **roles**.
- Ambiguous dates and numbers. `03/04/2024` can be March or April, and `1,234` can be 1.234 or 1234. Give **dateFormat**, **decimal** and **thousands** when you know them.
- Empty or duplicate column names get a name of their own.

`printDataset(dataset)` and `printProfile(dataset)` show the data and its statistics in the terminal, and `dataset.profile` gives them in code.

## CSV edge cases {#edge-cases}

These are read without any option: Windows, Unix and old Mac line endings; a separator at the end of every line; empty lines; quoted fields with separators and line breaks inside; a header with fewer names than columns; currency and percent signs around numbers. A file with only a header is refused, with the reason.

## Fixing a file {#fix}

Some files can be read but not turned into a table, for example when rows have more fields than the header. `Dataset.load` still returns a dataset, with **needsFixing** set, and the functions that need its data throw `DatasetNeedsFixingError`. `fixData` lists the problems and fixes them:

```ts
import { Dataset, fixData } from "spinoml";

const dataset = await Dataset.load("messy_customers.csv");
if (dataset.needsFixing) {
  console.log(dataset.needsFixing.reasons);
  const fixReport = await fixData("messy_customers.csv", "customers_fixed.csv");
  console.log(fixReport.problemsFound, fixReport.stepsApplied);
  await fixReport.saveFixScript("customers_fix.json");
}
```

It repairs, in this order: a title above the names, rows with too many or too few fields, names that are missing or repeated, the words that mean "missing", numbers, units, dates, and the words for true and false. Each of them has a default, which you can change or leave out:

```ts
import { fixData } from "spinoml";

const fixReport = await fixData("messy_customers.csv", "customers_fixed.csv", {
  ignore: ["booleans"],
  rows: "drop",
  units: { weight: { kg: 1, lb: 0.4536 } },
  dates: "MM/DD/YYYY",
});
```

The fix script replays the same steps on a new copy of the file: `fixData("new_file.csv", "fixed.csv", { steps: "customers_fix.json" })`. Every error, its default and its values are on the page of [fixData](#/docs/data/fixData), and [a tutorial](#/tutorials/fix-data) shows them on a file.

A model trained on the repaired dataset remembers how the file was written: **predict** reads a new file with the same marks for numbers, dates, missing values, true and false, and refuses one in another unit. For the other errors (a title, damaged rows, several units), repair the new file with the fix script, and give its dataset to **predict**.
