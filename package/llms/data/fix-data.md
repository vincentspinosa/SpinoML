# fixData

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

## fixData

Finds the errors of a file and repairs them, so that its preprocessing can start. `fixData("input.csv", "output.csv")` is enough: each error has a default repair. Each repair can also be set, for the whole table or for one column, or left out with `ignore`. The [tutorial](https://spinoml.com/#/tutorials/fix-data) shows both.

#### The errors, in the order of the repairs

Give a value with the parameter that has the name of the error.

| Error | Example | What is done by default | What you can give | If you ignore it |
|---|---|---|---|---|
| `title` | A line `Sales 2024` above the names | The lines above the names are removed, and written in the notes | The number of lines to remove: `2` | The first line gives the names: the file often can't be read |
| `rows` | A row with 4 fields for 3 columns | Extra fields are joined into the last column; short rows are completed with missing values | `"pad"`, `"drop"` or `"join"` | The file can't be read: `FixFailedError` |
| `names` | No name, or `price` twice | `column_3`, `price_2` | Nothing: only `ignore` | The names are still made different: a table can't have two columns with one name |
| `missing` | `NA`, `null`, `?` | The cell becomes missing | The words: `["NA", "unknown"]` | The words stay, and a column of numbers with such words stays a text |
| `numbers` | `$1,234.50`, `1.234,56 €`, `45%` | Plain numbers. The marks are found in the column, then in the rest of the file. A cell that is not a number becomes missing, with a note | `{ decimal: ",", thousands: "." }` | The column stays a text |
| `units` | `3 kg` and `5 lb` in one column | Not repaired: the column stays a text, and the report gives the parameter to write. With one unit only, `3 kg` is 3 | `"kg"`, `["kg", "cm"]` or `{ kg: 1, lb: 0.4536 }` | The column stays a text |
| `dates` | `31/12/2024` and `2024-01-05` | Every date is written `2024-12-31` | A format: `"MM/DD/YYYY"` | The column stays a text |
| `booleans` | `yes`, `No` and `TRUE` in one column | true and false | The words: `{ trueTokens: ["active"], falseTokens: ["closed"] }` | The column stays a text |

#### Day or month first?

`03/25/2024` reads in one way only, `03/04/2024` in two. In this order: what the other dates of the column show; what the other columns of dates show; and if nothing does, the month is the number beside the year. `03/04/2024` is then 3 April, `2024/03/04` is 4 March, and `03/2024/04`, with the year in the middle, is 3 April. The report marks these columns **toCheck**, and says what to give if the other reading is right.

#### What is not done here

Rows and columns that are empty stay, and so do missing values. They are for the preprocessing: [dropRowsMissing](llms/preprocessing/missing.md), [dropColumns](llms/preprocessing/featureSelection.md), [imputeSimple](llms/preprocessing/missing.md).

#### After the repair

A model trained on the fixed dataset remembers how the file was written. **predict** reads a new file with the same marks for numbers, dates and missing values, and refuses one in another unit. For the other errors, repair the new file with the same steps (**steps**), and give its dataset to **predict**.

The fixed file is a CSV file in UTF-8, with commas between the columns and points in the numbers. A column whose words already mean true and false, such as `oui` and `non`, is read as such and keeps its words: to write true and false, give them with **booleans**.

The input file is never changed. When the table still can't be read after the repairs, `FixFailedError` is thrown and nothing is written.

Signature:
```ts
function fixData(data: string | Dataset, outputFile?: string | null, options?: FixOptions): Promise<FixReport>;
```

Parameters:
- **data** (`string | Dataset`; required): A Dataset, or the path of a file (read as `Dataset.load` reads it).
- **outputFile** (`string | null`; optional, default `null`): Where to write the fixed file; null writes nothing.
- **options** (`FixOptions`; optional, default `{}`): What to do with each error.
  - **ignore** (`FixableError[]`; optional, default `[]`): The errors to leave as they are. The same error can't be both here and given a value below.
    - `"title"`: Lines above the names of the columns.
    - `"rows"`: Rows with too many or too few fields.
    - `"names"`: Columns with no name, or with the same name.
    - `"missing"`: Words that mean "missing".
    - `"numbers"`: Numbers with other marks, currency signs or percent signs.
    - `"units"`: Units written beside the numbers.
    - `"dates"`: Dates written in several ways.
    - `"booleans"`: Several words for true and false.
  - **title** (`number`; optional, default the lines found): How many lines to remove above the names of the columns. A whole number ≥ 0. Empty lines don't count.
  - **rows** (`"pad" | "drop" | "join"`; optional, default "join" when a row is too long, else "pad"): Rows with more or fewer fields than there are names. An extra field that holds a value is never lost: `"pad"` joins it too.
    - `"pad"`: A short row is completed with missing values.
    - `"drop"`: The row is removed.
    - `"join"`: The extra fields are joined into the last column; a short row is completed.
  - **missing** (`string[]`; optional, default the words found): The words that mean "missing". Your list replaces the default one: `["NA", "unknown"]`. By default: `NA`, `N/A`, `n/a`, `na`, `NaN`, `nan`, `null`, `NULL`, `Null`, `-`, `--`, `?`, `#N/A` and `<NA>` everywhere; `none`, `missing` and `unknown` in a column of numbers or dates only.
  - **numbers** (`NumberMarks | Record<string, NumberMarks>`; optional, default the marks found in each column): The decimal mark and the thousands separator. For the whole table, `{ decimal: "," }`, or by column, `{ price: { decimal: ",", thousands: "." } }`.
    - **decimal** (`"." | ","`; required): The decimal mark.
      - `"."`: `3.14`.
      - `","`: `3,14`.
    - **thousands** (`string | null`; optional, default the one found): The thousands separator. `null`: none.
  - **units** (`UnitChoice | Record<string, UnitChoice>`; optional, default a column with several units stays a text): The units written beside the numbers. - One unit: `"kg"`. • Several, each in its own columns: `["kg", "cm"]`. • Several in the same column, with what each is worth: `{ kg: 1, lb: 0.4536 }`. The unit worth 1 is that of the result. • By column: `{ weight: { kg: 1, lb: 0.4536 }, size: "cm" }`. A number without a unit is read in the unit of the result; `""` gives it another value.
  - **dates** (`DateFormatId | Record<string, DateFormatId>`; optional, default found in the column): How the dates are written. For the whole table, `"MM/DD/YYYY"`, or by column, `{ signup_date: "MM/DD/YYYY" }`. A date that this format can't read, but that reads in one way only, is still read.
    - `"YYYY-MM-DD"`: `2024-12-31`.
    - `"YYYY/MM/DD"`: `2024/12/31`.
    - `"DD/MM/YYYY"`: `31/12/2024`.
    - `"MM/DD/YYYY"`: `12/31/2024`.
    - `"DD-MM-YYYY"`: `31-12-2024`.
    - `"MM-DD-YYYY"`: `12-31-2024`.
  - **booleans** (`BooleanWords | Record<string, BooleanWords>`; optional, default the usual words): The words that mean true and false. For the whole table, your words are added to the usual ones. By column, `{ active: { trueTokens, falseTokens } }`, only yours count. The usual words: true, yes, y, t, 1, oui, vrai, and false, no, n, f, 0, non, faux, in small or capital letters.
    - **trueTokens** (`string[]`; required): The words that mean true, for example `["yes"]`.
    - **falseTokens** (`string[]`; required): The words that mean false, for example `["no"]`.
  - **steps** (`FixStep[] | string`; optional): Do these steps again, instead of looking for the errors. The steps of an earlier repair, or the path of the file that **saveFixScript** wrote. Only **into** can be given with it.
    - **op** (`string`; required): What the step does, and the fields it reads.
      - `"dropTitle"`: Removes the lines above the names. Reads **lines**.
      - `"ragged"`: Repairs the rows with a wrong number of fields. Reads **mode**.
      - `"renameHeaders"`: Gives a name of its own to each column.
      - `"unifyMissing"`: Turns words into missing values. Reads **tokens** and **column**.
      - `"normalizeNumbers"`: Writes the numbers with a point and no separator. Reads **column**, **decimal**, **thousands** and **mixed**.
      - `"toNumber"`: The same, and a cell that is not a number becomes missing. Reads the same fields.
      - `"toDecimal"`: Reads the column as decimal numbers. Reads **column**.
      - `"toText"`: Reads the column as text. Reads **column**.
      - `"convertUnits"`: Converts the numbers to one unit. Reads **column**, **units**, **decimal** and **thousands**.
      - `"unifyDates"`: Writes the dates as `2024-12-31`. Reads **column** and **format**.
      - `"unifyBooleans"`: Writes true and false. Reads **column**, **trueTokens** and **falseTokens**.
      - `"editCell"`: Writes one cell. Reads **row**, **column** and **value**.
    - **column** (`string | null`; optional): The column. `null`, for `"unifyMissing"`: every column.
    - **lines** (`number`; optional): How many lines to remove.
    - **mode** (`"pad" | "drop" | "join"`; optional): What to do with these rows.
      - `"pad"`: Complete the short ones with missing values.
      - `"drop"`: Remove them.
      - `"join"`: Join the extra fields into the last column.
    - **tokens** (`string[]`; optional): The words that mean "missing".
    - **decimal** (`"." | ","`; optional): The decimal mark.
      - `"."`: `3.14`.
      - `","`: `3,14`.
    - **thousands** (`string | null`; optional): The thousands separator. `null`: none.
    - **mixed** (`true`; optional): The column holds numbers written in both ways: each one is read by itself.
    - **units** (`Record<string, number>`; optional): What each unit is worth: `{ kg: 1, lb: 0.4536 }`.
    - **format** (`DateFormatId`; optional): How the dates are written.
      - `"YYYY-MM-DD"`: `2024-12-31`.
      - `"YYYY/MM/DD"`: `2024/12/31`.
      - `"DD/MM/YYYY"`: `31/12/2024`.
      - `"MM/DD/YYYY"`: `12/31/2024`.
      - `"DD-MM-YYYY"`: `31-12-2024`.
      - `"MM-DD-YYYY"`: `12-31-2024`.
    - **trueTokens, falseTokens** (`string[]`; optional): The words that mean true, and false.
    - **row** (`number`; optional): The data row, from 1.
    - **value** (`string`; optional): What to write.
  - **into** (`"same" | "new"`; optional, default `"same"`): When you give a `Dataset`: where the result goes.
    - `"same"`: The same dataset gets a new version.
    - `"new"`: A new dataset; yours stays as it was.

Returns:
- **result** (`Promise<FixReport>`): What was found and done, and the fixed dataset.
  - **ok** (`true`): Always true: a repair that fails throws `FixFailedError`.
  - **problemsFound** (`FixProblem[]`): The errors found, in the order of the repairs.
    - **error** (`FixableError`): The error.
      - (Its values: above, under fixData › options › ignore.)
    - **column** (`string | null`): The column; null for an error of the whole table.
    - **text** (`string`): What was found and, when the repair may not be right, what to give.
    - **fixed** (`boolean`): Whether it was repaired.
      - `true`: It was.
      - `false`: It was not: **ignore** names it, or only you can decide.
    - **toCheck** (`boolean`): Whether to check the repair.
      - `true`: The file doesn't say enough: the repair is a guess.
      - `false`: The file left no doubt.
  - **stepsApplied** (`FixStep[]`): The steps that ran.
    - (Its fields: above, under fixData › options › steps.)
  - **notes** (`object[]`): What was removed, renamed or joined, and the cells that a step could not read.
    - **step** (`number`): The position of the step, from 0.
    - **column** (`string | null`): The column.
    - **row** (`number | null`): The data row, from 0.
    - **value** (`string`): What the cell held.
    - **message** (`string`): What was done.
  - **outputFile** (`string | null`): The path of the file written, or null.
  - **dataset** (`Dataset`): The repaired dataset.
  - **fixScript** (`FixScriptFile`): The steps as a script, to do them again with **steps**.
    - **format** (`"spinoml-fix-script"`): The kind of file.
      - `"spinoml-fix-script"`: The only value.
    - **formatVersion** (`string`): The version of the format.
    - **name** (`string`): The script's name.
    - **datasetName** (`string | null`): The dataset it was made for.
    - **steps** (`FixStep[]`): Its steps.
      - (Its fields: above, under fixData › options › steps.)
    - **createdAt** (`string | undefined`): When it was made (ISO 8601).
  - `saveFixScript(file: string): Promise<string>`: Write **fixScript** as a JSON file; gives the path written.

Example:
```ts
import { fixData } from "spinoml/data";

const fixReport = await fixData("messy_customers.csv", "customers_fixed.csv");
console.log(fixReport.problemsFound);
const fixedDataset = fixReport.dataset;
console.log(fixedDataset.nRows);
await fixReport.saveFixScript("customers_fix_script.json");
```
