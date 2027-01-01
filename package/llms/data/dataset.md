# Dataset

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## Dataset

A `Dataset` is a table read from a CSV, TSV or TXT file, from an upload, from text, or from rows in memory. SpinoML detects the encoding, the separator, the header, the number format and the type of each column, and gives each column a role (feature, target, id…).

You get one from `Dataset.load` (a file), `Dataset.fromBuffer` (an upload), `Dataset.fromRows` (rows from JSON or a database), `Dataset.fromText` or `Dataset.tutorial`. Every preprocessing function, training and prediction takes one. A Dataset is never changed by a preprocessing step: each step returns a new handle, and **parent** and **lineage** say how it was made.

Its **profile** describes the data, and **rows**, **toCsv** and `printDataset` show or write the data.

Example:
```ts
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv", { target: "churned" });
console.log(dataset.nRows, dataset.nCols);
console.log(dataset.columns);
console.log(dataset.profile.summary);
```

## Dataset › Instantiate

`Dataset` has no public constructor: you obtain a Dataset from one of its static methods (**load**, **loadMany**, **loadZip**, **fromText**, **fromBuffer**, **fromRows**, **tutorial**), or as the result of a preprocessing function, a `DataScript` run, `fixData`, **setTarget**, **setRoles**, **duplicate** or **reload**. Every instance has the properties and methods below.

Properties and methods:
- **name** (`string`): The dataset's name (the file's name when loaded from a file).
- **fileName** (`string | null`): The file's name (null for a dataset made from text).
- **path** (`string | null`): The file's absolute path (null for text and for the tutorial dataset).
- **version** (`number`): The version: 1 when loaded, +1 for each change of the same handle (fixData, a script).
- **fingerprint** (`string`): A hash of this version's data.
- **nRows** (`number`): The number of data rows.
- **nCols** (`number`): The number of columns.
- **columns** (`DatasetColumn[]`): Each column's name, type, role and missing cells.
  - **name** (`string`): The column's name.
  - **type** (`StoredColumnType`): Its type.
    - `"Integer"`: Whole numbers.
    - `"Float"`: Decimal numbers.
    - `"Boolean"`: true or false.
    - `"Categorical"`: Categories: a text that repeats, such as a city.
    - `"Text"`: Free text, such as a comment.
    - `"Date"`: A day: `2024-12-31`.
    - `"Datetime"`: A day and a time, to the millisecond: `2024-12-31T18:30:00`.
  - **role** (`Role`): How a training uses it.
    - `"feature"`: The models learn from it.
    - `"target"`: The column to predict. One column at most.
    - `"id"`: An identifier: kept beside the data, never given to a model.
    - `"group"`: Rows with the same value belong together (one patient, one customer): `"group_kfold"` keeps them in the same part. One column at most.
    - `"time"`: The order of the rows in time, for `"temporal"` and `"time_series_cv"`. One column at most.
    - `"weight"`: How much each row counts in the training: a number, 0 or more, never missing (0: the row is not used). The models don't learn from it. One column at most.
    - `"stratify"`: Every part of a split gets the same share of each of its values. One column at most.
    - `"exclude"`: Left out of the training.
  - **missing** (`number`): Its number of missing cells.
- **scan** (`object | null`): What was detected when the file was read; null when the file needs fixing.
  - **resolvedSettings** (`object`): The value used for each option of **load**: **encoding**, **separator**, **header**, **decimal**, **thousands**….
  - **detections** (`object`): What was found by column: **numericAffixes** (currency signs, units) and **booleanTokens** (the words for true and false).
  - **inferences** (`object[]`): How the type of each column was chosen.
    - **columnName** (`string`): The column.
    - **storedType** (`StoredColumnType`): The type chosen.
      - (Its values: above, under Dataset › Instantiate › columns › type.)
    - **inferenceLabel** (`string`): The type, in words.
    - **rule** (`string`): The rule that chose it.
    - **identifierLike** (`boolean`): It looks like an identifier.
    - **overridden** (`boolean`): You gave the type yourself.
    - **numberFormatApplied** (`boolean`): Its numbers were written with other marks, or with a unit.
  - **warnings** (`string[]`): What to check.
- **needsFixing** (`{ stage: "decode" | "commit"; reasons: string[] } | null`): Why the file could not become a table: repair it with `fixData`. null when it could.
  - **stage** (`"decode" | "commit"`): Where it stopped.
    - `"decode"`: The text could not be read (its encoding).
    - `"commit"`: The text was read, but the rows do not make a table.
  - **reasons** (`string[]`): The reasons, to show.
- **warnings** (`string[]`): What to check: read them. For a file: numbers and dates that can be read in two ways, rounded numbers, dates kept as text, columns taken for identifiers. For the result of a script or of an operation, also what the steps said: rows removed by a condition, values that became missing, rows without a match.
- **loadedAt** (`string`): When the data was read (ISO 8601).
- **explorationFit** (`boolean`): A preprocessing step learned from every row of this dataset's source (no split): fine to explore, not to evaluate a model.
- **target** (`string | null`): The target column's name, or null.
- **roles** (`Record<string, Role>`): The role of each column, by name.
  - (Its values: above, under Dataset › Instantiate › columns › role.)
- **versions** (`DatasetVersion[]`): Every version of this handle.
  - **version** (`number`): The version.
  - **fingerprint** (`string`): Its fingerprint.
  - **madeBy** (`string | null`): What made it: null for the import, otherwise the operation (for example the name of a script).
- **parent** (`Dataset | null`): The dataset this one was made from (a preprocessing step, a script), or null.
- **lineage** (`object[]`): This dataset and its parents, the oldest first.
  - **name** (`string`): The dataset's name.
  - **version** (`number`): Its version.
  - **fingerprint** (`string`): Its fingerprint.
  - **madeBy** (`string | null`): What made it; null for a file that was read.
- **profile** (`DatasetProfile`): The summary statistics, frequencies, correlations and missing values of this version (computed once per version).
  - **formatVersion** (`string`): The version of this description.
  - **summary** (`ProfileSummaryRow[]`): The statistics of each column: counts, mean, quartiles, mode….
    - **column** (`string`): The column's name.
    - **kind** (`"numeric" | "categorical"`): Which statistics apply to it.
      - `"numeric"`: The mean, the quartiles… are given.
      - `"categorical"`: Only the counts, the mode and **mostFrequent** are given.
    - **count** (`number`): Its values that are not missing.
    - **missing** (`number`): Its missing values.
    - **mean** (`number | null`): The mean.
    - **stdSample** (`number | null`): The sample standard deviation (divided by n − 1).
    - **min** (`number | null`): The smallest value.
    - **q1** (`number | null`): The first quartile: 25 % of the values are below it.
    - **median** (`number | null`): The median: half of the values are below it.
    - **q3** (`number | null`): The third quartile: 75 % of the values are below it.
    - **max** (`number | null`): The largest value.
    - **skewness** (`number | null`): The skewness: 0 when the values spread the same way on both sides, above 0 with a long tail to the right.
    - **kurtosis** (`number | null`): The excess kurtosis: 0 for a bell curve, above 0 with more extreme values.
    - **mostFrequent** (`string | null`): Categories: the 8 most frequent, as `category:count(pp.p%)`, separated by `; `.
    - **uniqueCount** (`number`): Its number of different values.
    - **mode** (`number | string | null`): The most frequent value.
    - **modeCount** (`number`): How many times the mode occurs.
    - **cv** (`number | null`): The coefficient of variation: the standard deviation divided by the mean.
    - **zeroCount** (`number | null`): Its number of zeros.
    - **zeroFraction** (`number | null`): Its share of zeros, 0 to 1.
  - **frequencies** (`object[]`): The categories of each category or text column, the most frequent first.
    - **column** (`string`): The column's name.
    - **count** (`number`): Its values that are not missing.
    - **missing** (`number`): Its missing values.
    - **levels** (`object[]`): Its categories.
      - **category** (`string`): The category.
      - **count** (`number`): Its number of rows.
      - **proportion** (`number`): Its share of the rows, 0 to 1.
  - **targetFrequencies** (`object | null`): The balance of the classes of the target; null without a target that holds classes.
    - **columnName** (`string`): The target.
    - **classes** (`Array<{ label: string; count: number }>`): Each class, and its number of rows.
    - **missingCount** (`number`): Rows where the target is missing.
    - **entropy, normalizedEntropy** (`number`): How balanced the classes are. Normalized: 1 when they all have the same size.
    - **imbalanceRatio** (`number`): The size of the largest class divided by that of the smallest.
    - **majorityShare** (`number`): The share of the largest class, 0 to 1.
    - **warnings** (`string[]`): What to know, for example a class with very few rows.
  - **correlations** (`CorrelationResult`): The Pearson correlations of the numeric columns.
    - **method** (`"pearson" | "spearman" | "kendall"`): The coefficient.
      - `"pearson"`: How close the points are to a straight line.
      - `"spearman"`: How well one column goes up (or down) with the other, on the ranks.
      - `"kendall"`: The same idea, by counting the pairs of rows in the same order.
    - **columns** (`string[]`): The numeric columns, in the order of the matrix.
    - **matrix** (`Array<Array<number | null>>`): The correlation of each pair, −1 to 1; null when it can't be computed.
    - **pValues** (`Array<Array<number | null>>`): The p-value of each correlation.
    - **pairwiseCounts** (`number[][]`): The number of rows used for each pair (both values are present).
    - **undefinedReasons** (`Array<Array<string | null>>`): Why a correlation can't be computed, for example a constant column.
  - **missingValues** (`number`): The missing cells of the whole table.
  - **missingByColumn** (`Record<string, number>`): The missing cells of each column.
  - **coMissingness** (`object`): Which columns are missing in the same rows.
    - **columns** (`string[]`): The columns with missing values.
    - **missingCount** (`number[]`): Their missing cells.
    - **bothMissing** (`number[][]`): For each pair, the rows where both are missing.
    - **indicatorCorrelation** (`Array<Array<number | null>>`): For each pair, the correlation between “is missing” in one and in the other.
  - **version** (`number`): The version of the dataset that is described.
  - **fingerprint** (`string`): The fingerprint of that version.
- `static load(file: string, options?: DatasetLoadOptions): Promise<Dataset>`: Read a CSV, TSV or TXT file. See llms/data/reading.md.
- `static loadMany(files: readonly string[], options?: DatasetLoadOptions): Promise<Dataset[]>`: Read several files with the same options. See llms/data/reading.md.
- `static loadZip(file: string, options?: DatasetLoadOptions): Promise<Dataset[]>`: Read every table of a ZIP file. See llms/data/reading.md.
- `static fromText(csvText: string, options?): Promise<Dataset>`: Read CSV text. See llms/data/reading.md.
- `static fromBuffer(bytes: Uint8Array | ArrayBuffer, options?): Promise<Dataset>`: Read a CSV file received as bytes (an upload). See llms/data/reading.md.
- `static fromRows(rows: ReadonlyArray<Row>, options?: RowsOptions): Promise<Dataset>`: Make a dataset from rows in memory. See llms/data/reading.md.
- `static tutorial(): Promise<Dataset>`: The tutorial dataset. See llms/data/reading.md.
- `correlations(method?: "pearson" | "spearman" | "kendall"): CorrelationResult`: The correlations of the numeric columns.
- `setTarget(column: string | number | null): Dataset`: The same data with another target (a new handle).
- `setRoles(roles: Record<string, Role>): Dataset`: The same data with these column roles (a new handle).
- `duplicate(name?: string): Dataset`: The same data under another name (a new handle).
- `rows(selection?: RowSelection): Array<Record<string, CellValue>>`: The rows as plain objects.
- `toCsv(file: string, options?: CsvOptions): Promise<string>`: Write the data as CSV.
- `toCsvText(options?: CsvOptions): string`: The data as a CSV text.
- `compare(other: Dataset): SchemaDiffResult`: Compare the columns and row counts of two datasets.
- `isStale(): Promise<boolean>`: Whether the source file changed since it was read.
- `reload(): Promise<Dataset>`: Read the source file again.
- `toJSON(): Record<string, unknown>`: A plain description of the dataset (name, size, columns, version).

Example:
```ts
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
console.log(dataset.name, dataset.version, dataset.fingerprint);
console.log(dataset.target, dataset.roles);
```

## Dataset › correlations

The correlation matrix with p-values. The profile's correlations are the Pearson ones.

Signature:
```ts
correlations(method?: "pearson" | "spearman" | "kendall"): CorrelationResult;
```

Parameters:
- **method** (`"pearson" | "spearman" | "kendall"`; optional, default `"pearson"`): The correlation coefficient.
  - `"pearson"`: How close the points are to a straight line.
  - `"spearman"`: How well one column goes up (or down) with the other, on the ranks: a curve counts too.
  - `"kendall"`: The same idea, by counting the pairs of rows in the same order. For small datasets and many equal values.

Returns:
- **result** (`CorrelationResult`): The matrix and its details.
  - (Its fields: above, under Dataset › Instantiate › profile › correlations.)

Example:
```ts
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
const spearmanCorrelations = dataset.correlations("spearman");
console.log(spearmanCorrelations.columns, spearmanCorrelations.matrix);
```

## Dataset › setTarget

Returns a new handle on the same data whose target is **column** (its role becomes "target"; the previous target becomes a feature). The dataset itself is not changed.

Signature:
```ts
setTarget(column: string | number | null): Dataset;
```

Parameters:
- **column** (`string | number | null`; required): The column's name or 0-based index; null: no target.

Returns:
- **result** (`Dataset`): A new handle.

Example:
```ts
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = rawDataset.setTarget("churned");
console.log(newDataset.target);
```

## Dataset › setRoles

Returns a new handle with these roles; the other columns keep theirs. Roles say how a training uses a column: only `feature` columns are features, `id` columns are kept aside, `group` and `time` columns drive the matching protocols, `weight` weights the rows, `exclude` is ignored.

Signature:
```ts
setRoles(roles: Record<string, Role>): Dataset;
```

Parameters:
- **roles** (`Record<string, Role>`; required): `{ column_name: role }`.
  - (Its values: above, under Dataset › Instantiate › columns › role.)

Returns:
- **result** (`Dataset`): A new handle.

Example:
```ts
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = rawDataset.setRoles({ customer_id: "id", city: "group" });
console.log(newDataset.roles);
```

## Dataset › duplicate

Returns a new handle on the same data with another name.

Signature:
```ts
duplicate(name?: string): Dataset;
```

Parameters:
- **name** (`string`; optional, default `"<name> (copy)"`): The new name.

Returns:
- **result** (`Dataset`): A new handle.

Example:
```ts
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = rawDataset.duplicate("customers_backup.csv");
console.log(newDataset.name);
```

## Dataset › rows

Each row is `{ column_name: value }`. Values: Integer and Float as numbers (an Integer beyond ±2^53 as text, to stay exact), Boolean as booleans, Categorical and Text as strings, Date as "YYYY-MM-DD", Datetime as ISO 8601 text, a missing cell as null.

Signature:
```ts
rows(selection?: RowSelection): Array<Record<string, CellValue>>;
```

Parameters:
- **selection** (`RowSelection`; optional, default `null`): Which rows: all of them, a list, or a range. - `null`: every row. • A list of row numbers, from 0. A negative one counts from the end: `[0, 5, -1]`. • A range, as a slice in Python: `{ start: 0, stop: 50, step: 2 }`. A selection with no row, or with a row that doesn't exist, throws `RowSelectionError`.
  - **start** (`number | null`; optional, default `0`): The first row. A negative number counts from the end.
  - **stop** (`number | null`; optional, default the number of rows): The row after the last one. A negative number counts from the end.
  - **step** (`number | null`; optional, default `1`): One row in **step**. A negative number goes backwards, and 0 is refused.

Returns:
- **result** (`Array<Record<string, CellValue>>`): The selected rows.

Example:
```ts
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
const firstRows = dataset.rows({ start: 0, stop: 5 });
const lastRow = dataset.rows([-1]);
console.log(firstRows, lastRow);
```

## Dataset › toCsv

Writes the data. Writing over the file the dataset was read from throws `OutputCollisionError`.

Signature:
```ts
toCsv(file: string, options?: CsvOptions): Promise<string>;
```

Parameters:
- **file** (`string`; required): The path to write.
- **options** (`CsvOptions`; optional, default `{}`): How the file is written.
  - **separator** (`"," | ";" | "\t" | "|"`; optional, default `","`): What separates the fields.
    - `","`: Comma.
    - `";"`: Semicolon: for Excel in many European countries.
    - `"\t"`: Tab: a TSV file.
    - `"|"`: Pipe.
  - **decimal** (`"." | ","`; optional, default `"."`): The decimal mark.
    - `"."`: `3.14`.
    - `","`: `3,14`: choose another separator than the comma.
  - **naToken** (`string`; optional, default `""`): What is written for a missing value.
  - **includeRowIds** (`boolean`; optional, default `false`): Add the identifiers that SpinoML gives to the rows, as the first column.
  - **bom** (`boolean`; optional, default `false`): Start the file with a byte-order mark: Excel then reads the accents well.
  - **lineEnding** (`"\n" | "\r\n"`; optional, default `"\n"`): What ends each line.
    - `"\n"`: Linux and macOS.
    - `"\r\n"`: Windows.

Returns:
- **result** (`Promise<string>`): The path written.

Example:
```ts
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
const writtenPath = await dataset.toCsv("customers_semicolon.csv", { separator: ";", decimal: "," });
console.log(writtenPath);
```

## Dataset › toCsvText

Gives the text **toCsv** writes, to send it in a response or store it without a file.

Signature:
```ts
toCsvText(options?: CsvOptions): string;
```

Parameters:
- **options** (`CsvOptions`; optional, default `{}`): How the text is written.
  - (Its fields: above, under Dataset › toCsv › options.)

Returns:
- **result** (`string`): The CSV text.

Example:
```ts
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
const csvText = dataset.toCsvText({ separator: ";" });
console.log(csvText.length);
```

## Dataset › compare

Lists the columns found in only one of the datasets, the columns whose type differs, the columns that are the same, and both row counts: useful before predicting on new data.

Signature:
```ts
compare(other: Dataset): SchemaDiffResult;
```

Parameters:
- **other** (`Dataset`; required): The other dataset.

Returns:
- **result** (`SchemaDiffResult`): The differences.
  - **onlyA** (`string[]`): Columns only in this dataset.
  - **onlyB** (`string[]`): Columns only in `other`.
  - **typeChanged** (`object[]`): Columns whose type differs.
    - **name** (`string`): The column.
    - **a** (`string`): Its type in this dataset.
    - **b** (`string`): Its type in `other`.
  - **same** (`string[]`): Columns with the same name and type.
  - **rowsA** (`number`): This dataset's rows.
  - **rowsB** (`number`): `other`'s rows.

Example:
```ts
import { Dataset } from "spinoml/data";

const trainingDataset = await Dataset.load("train.csv");
const newDataset = await Dataset.load("new_customers.csv");
const differences = trainingDataset.compare(newDataset);
console.log(differences.onlyA, differences.typeChanged);
```

## Dataset › isStale

Compares the file on disk with the bytes that were read. A dataset made from text, or the tutorial, is never stale.

Signature:
```ts
isStale(): Promise<boolean>;
```

Returns:
- **result** (`Promise<boolean>`): true when the file changed or disappeared.

Example:
```ts
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
const fileChanged = await dataset.isStale();
console.log(fileChanged);
```

## Dataset › reload

Reads the file again with the same options and returns a new handle (this one is kept as it was).

Signature:
```ts
reload(): Promise<Dataset>;
```

Returns:
- **result** (`Promise<Dataset>`): A new handle on the file's current content.

Example:
```ts
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = (await rawDataset.isStale()) ? await rawDataset.reload() : rawDataset;
console.log(newDataset.nRows);
```

## Dataset › toJSON

What `JSON.stringify(dataset)` writes: the name, file name, version, fingerprint, number of rows and columns, the columns and **needsFixing** (not the data).

Signature:
```ts
toJSON(): Record<string, unknown>;
```

Returns:
- **result** (`Record<string, unknown>`): **name**, **fileName**, **version**, **fingerprint**, **nRows**, **nCols**, **columns** and **needsFixing**: the properties of the same names.

Example:
```ts
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
console.log(JSON.stringify(dataset, null, 2));
```
