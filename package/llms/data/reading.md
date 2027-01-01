# Reading data

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## Reading files

`Dataset.load` reads a CSV, TSV or TXT file, `Dataset.fromBuffer` a file received as bytes, and `Dataset.fromText` a text. The three detect the format of the data the same way. Every detection can be replaced by an option.

### What is detected

| Option of `Dataset.load` | What is detected |
|---|---|
| **encoding** | UTF-8 (with or without BOM), UTF-16 little- and big-endian (with or without BOM), Windows-1252 and ISO-8859-1 |
| **separator** | comma, semicolon, tab or pipe; Excel's `sep=` first line. Any other separator can be given |
| **header** | whether the first row holds the column names or data |
| **decimal**, **thousands** | the decimal mark (`.` or `,`) and the thousands separator |
| **missingTokens** | empty cells, and spellings such as `NA`, `NaN`, `null`, `-` and `?` |
| **dateFormat** | dates written `2024-12-31`. Written another way, they stay texts, and `dataset.warnings` gives the option that reads them |
| **columns** | the type of each column: integer, decimal, boolean, category, text, date, or date and time |

The other options (quote and escape characters, rows to skip, comment lines…) are described in Dataset.load (in this file).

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

### What to check

- A column of numbers that are not quantities, such as a postal code or a category written `1`, `2`, `3`. Give its type: `{ name: "zip_code", type: "Categorical" }`.
- An identifier. SpinoML gives the role `id` to a column that looks like one, and a training leaves it out. Correct the roles with **idColumn** or **roles**.
- Ambiguous dates and numbers. `03/04/2024` can be March or April, and `1,234` can be 1.234 or 1234. Give **dateFormat**, **decimal** and **thousands** when you know them.
- Empty or duplicate column names get a name of their own.

`printDataset(dataset)` and `printProfile(dataset)` show the data and its statistics in the terminal, and `dataset.profile` gives them in code.

### CSV edge cases

These are read without any option: Windows, Unix and old Mac line endings; a separator at the end of every line; empty lines; quoted fields with separators and line breaks inside; a header with fewer names than columns; currency and percent signs around numbers. A file with only a header is refused, with the reason.

### Fixing a file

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

The fix script replays the same steps on a new copy of the file: `fixData("new_file.csv", "fixed.csv", { steps: "customers_fix.json" })`. Every error, its default and its values are on the page of [fixData](llms/data/fix-data.md), and [a tutorial](https://spinoml.com/#/tutorials/fix-data) shows them on a file.

A model trained on the repaired dataset remembers how the file was written: **predict** reads a new file with the same marks for numbers, dates, missing values, true and false, and refuses one in another unit. For the other errors (a title, damaged rows, several units), repair the new file with the fix script, and give its dataset to **predict**.

## Dataset › load

Reads the file. The file extension does not matter: a comma, semicolon, tab or pipe separated file is detected. When the file cannot be imported as it is (rows of different lengths, undecodable bytes…), the Dataset is still returned with **needsFixing** set, and the functions that need its data throw `DatasetNeedsFixingError`: fix it with `fixData`.

A file of more than 5 MB is read in a thread of its own: your program keeps answering. A file that needs more memory than there is throws `MemoryLimitError`, and your program keeps running.

Signature:
```ts
static load(file: string, options?: DatasetLoadOptions): Promise<Dataset>;
```

Parameters:
- **file** (`string`; required): The file's path (relative to the current directory, or absolute).
- **options** (`DatasetLoadOptions`; optional, default `{}`): How the file is read (omitted: detected).
  - **encoding** (`"auto" | ImportEncoding`; optional, default `"auto"`): The character encoding of the file.
    - `"auto"`: It is detected.
    - `"utf-8"`: The usual encoding.
    - `"utf-8-bom"`: UTF-8 with a byte-order mark, as Excel writes it.
    - `"utf-16le"`: UTF-16, little-endian.
    - `"utf-16be"`: UTF-16, big-endian.
    - `"iso-8859-1"`: Latin-1: Western Europe, older files.
    - `"windows-1252"`: Western Europe, older Windows files.
  - **separator** (`string`; optional, default `"auto"`): What separates the fields. Any text that is not empty. `"auto"` detects a comma, a semicolon, a tab or a pipe. Give the separator to force it: `"\t"` for a TSV file.
  - **quoteChar** (`string`; optional, default `"\""`): The character around a field that holds a separator. Exactly one character.
  - **escapeChar** (`string`; optional, default `"\""`): The character before a quote inside a quoted field. Exactly one character.
  - **header** (`"auto" | "present" | "absent" | boolean`; optional, default `"auto"`): Whether the first row holds the names of the columns.
    - `"auto"`: It is detected.
    - `"present"`: The first row holds the names.
    - `"absent"`: The first row is data: the columns are named `column_1`, `column_2`….
    - `true`: The same as `"present"`.
    - `false`: The same as `"absent"`.
  - **skipRows** (`number`; optional, default `0`): Rows to skip at the top of the file, before the header. A whole number ≥ 0.
  - **skipFooterRows** (`number`; optional, default `0`): Rows to skip at the end of the file. A whole number ≥ 0.
  - **commentPrefix** (`string | null`; optional, default `null`): Lines that start with this text are ignored. For example `"#"`. `null` or `""`: no line is a comment.
  - **trim** (`boolean`; optional, default `true`): Remove the spaces around every field.
    - `true`: Removed.
    - `false`: Kept: `Paris` and ` Paris` are two values.
  - **decimal** (`"auto" | "." | ","`; optional, default `"auto"`): The decimal mark of the numbers.
    - `"auto"`: It is detected.
    - `"."`: `3.14`.
    - `","`: `3,14`.
  - **thousands** (`"auto" | ThousandsSeparator`; optional, default `"auto"`): The thousands separator of the numbers.
    - `"auto"`: It is detected.
    - `","`: `1,234`.
    - `"."`: `1.234`.
    - `" "`: `1 234`.
    - `"'"`: `1'234`.
    - `null`: None.
  - **missingTokens** (`string[]`; optional, default `["", "NA", "N/A", "n/a", "NaN", "nan", "null", "NULL", "#N/A", "-", "?"]`): The words read as a missing value, in every column. Your list replaces the default one: `["", "NA", "unknown"]`. An empty cell is always missing.
  - **columnMissingTokens** (`Record<string, string[]>`; optional): The words read as a missing value, for some columns. `{ column_name: [words] }`, for example `{ age: ["-1"] }`.
  - **booleanTokens** (`"auto" | BooleanTokens`; optional, default `"auto"`): The words read as true and false.
    - `"auto"`: They are detected: yes and no, true and false….
    - **trueTokens** (`string[]`; required): The words that mean true, for example `["yes"]`.
    - **falseTokens** (`string[]`; required): The words that mean false, for example `["no"]`.
  - **columnBooleanTokens** (`Record<string, BooleanTokens>`; optional): The words read as true and false, for some columns. `{ column_name: { trueTokens, falseTokens } }`.
    - **trueTokens** (`string[]`; required): The words that mean true, for example `["yes"]`.
    - **falseTokens** (`string[]`; required): The words that mean false, for example `["no"]`.
  - **numericAffixes** (`"auto" | "off" | Record<string, NumericAffix>`; optional, default `"auto"`): Currency signs, percent signs and units around the numbers. Or by column: `{ price: { prefix: "$", suffix: "" } }`.
    - `"auto"`: They are detected and removed: `$12` is read 12.
    - `"off"`: They are not removed: the column stays a text.
    - **prefix** (`string`; required): The text before the number: `"$"`, or `""` for none.
    - **suffix** (`string`; required): The text after the number: `" kg"`, or `""` for none.
  - **dateFormat** (`DateFormatId`; optional, default `"YYYY-MM-DD"`): How the dates are written, in every column of dates.
    - `"YYYY-MM-DD"`: `2024-12-31`.
    - `"YYYY/MM/DD"`: `2024/12/31`.
    - `"DD/MM/YYYY"`: `31/12/2024`.
    - `"MM/DD/YYYY"`: `12/31/2024`.
    - `"DD-MM-YYYY"`: `31-12-2024`.
    - `"MM-DD-YYYY"`: `12-31-2024`.
  - **columnDateFormats** (`Record<string, DateFormatId>`; optional): How the dates are written, for some columns. `{ column_name: format }`, for example `{ signup_date: "DD/MM/YYYY" }`.
    - `"YYYY-MM-DD"`: `2024-12-31`.
    - `"YYYY/MM/DD"`: `2024/12/31`.
    - `"DD/MM/YYYY"`: `31/12/2024`.
    - `"MM/DD/YYYY"`: `12/31/2024`.
    - `"DD-MM-YYYY"`: `31-12-2024`.
    - `"MM-DD-YYYY"`: `12-31-2024`.
  - **columns** (`ColumnTypeOption[]`; optional): The type of some columns, instead of the detected one. One object for each column: `[{ name: "zip_code", type: "Categorical" }]`.
    - **name** (`string`; required): The column's name.
    - **type** (`StoredColumnType`; required): Its type.
      - `"Integer"`: Whole numbers.
      - `"Float"`: Decimal numbers.
      - `"Boolean"`: true or false.
      - `"Categorical"`: Categories: a text that repeats, such as a city.
      - `"Text"`: Free text, such as a comment.
      - `"Date"`: A day: `2024-12-31`.
      - `"Datetime"`: A day and a time, to the millisecond: `2024-12-31T18:30:00`.
    - **convertFailuresToMissing** (`boolean`; optional, default `false`): What to do with a value that can't be converted.
      - `true`: It becomes missing.
      - `false`: The file is not read, and the message lists the rows.
  - **raggedPolicy** (`"pad_missing" | "reject"`; optional, default `"pad_missing"`): What to do with rows that have fewer fields than the header.
    - `"pad_missing"`: The fields that lack become missing values.
    - `"reject"`: The file is not read: **needsFixing** says why.
  - **idColumn** (`string`; optional): The column that identifies the rows: it gets the role `"id"`. It stays in the data, and no model learns from it.
  - **numericPolicy** (`object`; optional): What to do with numbers that can't be stored exactly.
    - **underflow** (`boolean`; optional, default `false`): Numbers too close to 0, such as `1e-400`.
      - `true`: They become 0.
      - `false`: The file is not read.
    - **excess** (`boolean`; optional, default `true`): Numbers with more digits than can be stored (about 16).
      - `true`: They are rounded, and a warning says so.
      - `false`: The file is not read.
    - **columns** (`Record<string, { underflow?: boolean; excess?: boolean }>`; optional): The same two choices, for some columns: `{ weight: { excess: false } }`.
      - **underflow** (`boolean`; optional, default `false`): Numbers too close to 0.
        - `true`: They become 0.
        - `false`: The file is not read.
      - **excess** (`boolean`; optional, default `true`): Numbers with too many digits.
        - `true`: They are rounded.
        - `false`: The file is not read.
  - **roles** (`Record<string, Role>`; optional): The role of some columns, by name. `{ column_name: role }`. Without it, a column that looks like an identifier gets `"id"` (from 20 rows), and the others `"feature"`.
    - `"feature"`: The models learn from it.
    - `"target"`: The column to predict. One column at most.
    - `"id"`: An identifier: kept beside the data, never given to a model.
    - `"group"`: Rows with the same value belong together (one patient, one customer): `"group_kfold"` keeps them in the same part. One column at most.
    - `"time"`: The order of the rows in time, for `"temporal"` and `"time_series_cv"`. One column at most.
    - `"weight"`: How much each row counts in the training: a number, 0 or more, never missing (0: the row is not used). The models don't learn from it. One column at most.
    - `"stratify"`: Every part of a split gets the same share of each of its values. One column at most.
    - `"exclude"`: Left out of the training.
  - **target** (`string`; optional): The column to predict: it gets the role `"target"`.

Returns:
- **result** (`Promise<Dataset>`): The dataset.

Example:
```ts
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.tsv", { separator: "\t", target: "churned", idColumn: "customer_id" });
console.log(dataset.columns);
```

## Dataset › loadMany

Reads the files one after the other with the same options: useful for a training, a validation and a test file.

Signature:
```ts
static loadMany(files: readonly string[], options?: DatasetLoadOptions): Promise<Dataset[]>;
```

Parameters:
- **files** (`readonly string[]`; required): The files' paths.
- **options** (`DatasetLoadOptions`; optional, default `{}`): How every file is read (the same options for all).
  - (Its fields: above, under Dataset › load › options.)

Returns:
- **result** (`Promise<Dataset[]>`): The datasets, in the order of **files**.

Example:
```ts
import { Dataset } from "spinoml/data";

const [trainingDataset, testDataset] = await Dataset.loadMany(["train.csv", "test.csv"], { target: "churned" });
console.log(trainingDataset.nRows, testDataset.nRows);
```

## Dataset › loadZip

Reads a ZIP with several tables in it: one Dataset per CSV, TSV or TXT file, in the ZIP's order, each read as **load** reads a file. A ZIP with no table throws `UnsupportedFormatError`.

Signature:
```ts
static loadZip(file: string, options?: DatasetLoadOptions): Promise<Dataset[]>;
```

Parameters:
- **file** (`string`; required): The ZIP's path.
- **options** (`DatasetLoadOptions`; optional, default `{}`): How every table is read (the same options for all).
  - (Its fields: above, under Dataset › load › options.)

Returns:
- **result** (`Promise<Dataset[]>`): The datasets, named after the files in the ZIP.

Example:
```ts
import { Dataset } from "spinoml/data";

const [trainingDataset, testDataset] = await Dataset.loadZip("customers.zip");
console.log(trainingDataset?.name, testDataset?.nRows);
```

## Dataset › fromText

Imports text as if it were a file's content. **fileName** and **path** are then null.

Signature:
```ts
static fromText(csvText: string, options?: DatasetLoadOptions & { name?: string }): Promise<Dataset>;
```

Parameters:
- **csvText** (`string`; required): The text, with its header line.
- **options** (`DatasetLoadOptions`; optional, default `{}`): How the text is read, and **name**.
  - (Its fields: above, under Dataset › load › options.)
- **options.name** (`string`; optional, default `"dataset.csv"`): The dataset's name (a non-empty string).

Returns:
- **result** (`Promise<Dataset>`): The dataset.

Example:
```ts
import { Dataset } from "spinoml/data";

const dataset = await Dataset.fromText("age,income\n31,42000\n45,58000\n", { name: "small.csv" });
console.log(dataset.rows());
```

## Dataset › fromBuffer

Reads a CSV, TSV or TXT file you hold in memory, such as a file uploaded to your server or downloaded from object storage. The encoding, the separator and the types are detected as **load** detects them. **fileName** and **path** are then null.

Signature:
```ts
static fromBuffer(bytes: Uint8Array | ArrayBuffer, options?: DatasetLoadOptions & { name?: string }): Promise<Dataset>;
```

Parameters:
- **bytes** (`Uint8Array | ArrayBuffer`; required): The file's bytes (a Node.js `Buffer` is a `Uint8Array`).
- **options** (`DatasetLoadOptions`; optional, default `{}`): How the file is read, and **name**.
  - (Its fields: above, under Dataset › load › options.)
- **options.name** (`string`; optional, default `"dataset.csv"`): The dataset's name (a non-empty string).

Returns:
- **result** (`Promise<Dataset>`): The dataset.

Example:
```ts
import { readFile } from "node:fs/promises";
import { Dataset } from "spinoml/data";

const uploadedBytes = await readFile("customers.csv");
const dataset = await Dataset.fromBuffer(uploadedBytes, { name: "customers.csv", target: "churned" });
console.log(dataset.nRows, dataset.columns);
```

## Dataset › fromRows

Makes a dataset from plain objects, such as the body of a request or the result of a database query. Numbers and booleans keep their type. In a column of strings, the type is detected as in a CSV file: dates, categories, text, and `"yes"` / `"no"` as booleans. Give **types** to choose the type yourself, for example for a postal code.

Signature:
```ts
static fromRows(rows: ReadonlyArray<Row>, options?: RowsOptions): Promise<Dataset>;
```

Parameters:
- **rows** (`ReadonlyArray<Row>`; required): The rows, as plain objects. `{ column_name: value }`, as `JSON.parse` gives them. A value is a string, a number, a bigint, a boolean, a `Date` or null. `null`, `undefined`, `NaN`, an empty string and an absent key are missing values. A key written in another way (`Income` for `income`) is refused.
- **options** (`RowsOptions`; optional, default `{}`): The name, types and roles.
  - **name** (`string`; optional, default `"dataset.csv"`): The dataset's name.
  - **types** (`Record<string, StoredColumnType>`; optional): The type of some columns, instead of the detected one. `{ column_name: type }`, for example `{ zip_code: "Categorical" }`.
    - (Its values: above, under Dataset › load › options › columns › type.)
  - **roles** (`Record<string, Role>`; optional): The role of some columns, by name. `{ column_name: role }`, for example `{ customer_id: "id" }`.
    - (Its values: above, under Dataset › load › options › roles.)
  - **target** (`string`; optional): The target column (its role becomes `"target"`).
  - **idColumn** (`string`; optional): The identifier column: its role becomes `"id"`.

Returns:
- **result** (`Promise<Dataset>`): The dataset.

Example:
```ts
import { Dataset } from "spinoml/data";

const customerRows = [
  { age: 31, city: "Paris", zip_code: "75001", churned: false },
  { age: 45, city: "Lyon", zip_code: "69002", churned: true },
];
const dataset = await Dataset.fromRows(customerRows, { types: { zip_code: "Categorical" }, target: "churned" });
console.log(dataset.columns);
```

## Dataset › tutorial

The dataset of [Get Started](llms/get-started.md): 569 rows, 32 columns (an id, the diagnosis `M` or `B`, and 30 features), shipped in the package. Source: UCI Machine Learning Repository, CC BY 4.0.

Signature:
```ts
static tutorial(): Promise<Dataset>;
```

Returns:
- **result** (`Promise<Dataset>`): The tutorial dataset.

Example:
```ts
import { Dataset } from "spinoml/data";

const dataset = await Dataset.tutorial();
console.log(dataset.name, dataset.nRows);
```
