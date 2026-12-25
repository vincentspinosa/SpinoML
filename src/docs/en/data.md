The **Data** page has four views: **Import** reads a CSV, TSV or TXT file (the separator is detected) into the session, **Preprocessing** builds the script that prepares it, **Fix Dataset** repairs a file that could not be read cleanly, and **Datasets** lists what the session holds. The tabs at the top switch between them.

## Importing a file {#import}

Choose a CSV (or TSV, or any delimited text) file. SpinoML scans it, fills in every option it can detect, and adds the dataset to the session as soon as the scan succeeds. The options are shown so that you can check and correct them: each change scans the file again and updates the same dataset (one dataset per file). If a file with the same name is already in the session, you choose to add a number to the new one, replace the existing one, or cancel.

When the scan fails, the message says why: enter the formatting yourself and scan again. A file whose fields can be read but not turned into a table of values (for example rows with more fields than the header) is still imported, marked **Needs fixing**: it can be used only in Fix Dataset and the Datasets view until it is fixed.

| Option | What is detected |
|---|---|
| Text encoding | UTF-8 (with or without BOM), UTF-16 little- and big-endian (with or without BOM), Windows-1252 and ISO-8859-1 |
| Column separator | comma, semicolon, tab or pipe; Excel's `sep=` first line (any other separator can be typed) |
| First row | header or data |
| Decimal mark and thousands separator | `.` or `,`; a best guess with its confidence when the file is ambiguous |
| Missing values | empty cells, plus tokens such as `NA`, `NaN`, `null`, `-` and `?` |
| Date format | the formats found in date-like columns |
| Column types | number, integer, category, text, boolean, date |

**More options** gives the quote and escape characters, lines to skip before the header, rows to drop at the end, comment lines, trimming and extra missing-value tokens.

## What was found {#findings}

After the scan, a card lists what SpinoML noticed and what it did about it, for example:

- a column that looks like an identifier (its index is given; it is kept, and **Delete ID column** in Preprocessing removes it);
- duplicate or empty column names, made unique (`col_<n>`);
- rows with fewer or more fields than the header;
- a column whose number format or dates are ambiguous.

You can change a column's type in the column list (one by one, or all the columns of a type at once); a new scan keeps your changes when it can and says when it could not.

## CSV edge cases {#edge-cases}

The importer handles, among others: Windows, Unix and old Mac line endings; a trailing separator at the end of every line (as in the tutorial file); empty lines; comment lines; quoted fields with separators and line breaks inside; a header with fewer names than columns; files with only a header (refused, with the reason); currency and percent signs; and mixed date formats (reported).

## Fix Dataset {#fix}

**Fix Dataset** repairs a dataset with a **Fix script**: a list of steps that work on the fields as written in the file, before any typing. Datasets that need fixing come first in its list. The problems found are listed, each with its fix ready to add:

| Step | What it does |
|---|---|
| Rows with a different number of fields | pad short rows with missing values, drop the rows, or join the extra fields into the last column |
| Rename empty or duplicate headers | `column_<n>` for an empty name, `<name>_2` for a repeated one |
| Drop empty rows and columns | rows, then columns, with no value |
| Unify missing-value spellings | `NA`, `null`, `?`… become missing, in one column or all |
| Clean number spellings | decimal comma, thousands separators, currency and percent signs, spaces |
| Column to number | the same cleaning; cells that are still not numbers become missing and are listed |
| Integers and decimals to decimals, column to text | the column's type when the table is scanned again |
| Unify date formats | every date written as `YYYY-MM-DD`; a date that reads two ways is listed so you can choose |
| Unify true / false spellings | `yes`, `Y`, `TRUE`… become true or false |
| Decode again with another encoding | while the original file is still in memory |
| Edit one cell | a row number, a column and the new value |

**Run fixes** applies the steps, scans the result again and updates the dataset in memory (no new dataset; its origin shows *fixed by* the script). "Needs fixing" is cleared when the file can be read as a table of values. **Download Fix Script** saves the script as a file, so a fix can be replayed on a new copy of the same file.

## Datasets {#datasets}

The **Datasets** view lists the session's datasets with their versions: each run of a script that produces data adds a version, so you can go back to an earlier one. Below the list, choose a dataset in the select to explore it: its **Profile** (the type, missing values and summary statistics of every column), its **Versions**, and its **Data**.

> [!NOTE]
> The session lives in this browser tab, and nothing is kept after you close it: download the datasets you want to keep (see [Keeping your work](#/docs/nocode/accounts#keep)).
