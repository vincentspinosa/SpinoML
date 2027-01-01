# Preprocessing: Dates

Each operation is a step of a script, `script.add("<id>", { columns, …settings })`, given to a training (llms/data/scripts.md), or a function called on a dataset, `await fn(dataset, { columns, …settings })`. The settings are the same.

## date_parts (function dateParts)

Date parts: Extract calendar fields from date / datetime columns: year, quarter, month, day, day of week (Monday = 0), day of year, ISO week, hour, minute, second, weekend / month / quarter / year start and end flags, and the day and month names (English). New columns: day_year, day_month… To rename one: `rename_column`.

Matches `pandas Series.dt accessors`.

Values with a UTC offset are read in their own local time.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Date`, `Datetime`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **parts** (`string[]`; optional, default `["year","month","day","dayofweek"]`): The parts to take, each in its own column. A list of texts.
  - `"year"`: The year: 2024.
  - `"quarter"`: The quarter, 1 to 4.
  - `"month"`: The month, 1 to 12.
  - `"day"`: The day of the month, 1 to 31.
  - `"dayofweek"`: The day of the week: Monday is 0, Sunday is 6.
  - `"dayofyear"`: The day of the year, 1 to 366.
  - `"weekofyear"`: The ISO week, 1 to 53.
  - `"hour"`: The hour, 0 to 23.
  - `"minute"`: The minute, 0 to 59.
  - `"second"`: The second, 0 to 59.
  - `"is_weekend"`: 1 on a Saturday or a Sunday, else 0.
  - `"is_month_start"`: 1 on the first day of a month, else 0.
  - `"is_month_end"`: 1 on the last day of a month, else 0.
  - `"is_quarter_start"`: 1 on the first day of a quarter, else 0.
  - `"is_quarter_end"`: 1 on the last day of a quarter, else 0.
  - `"is_year_start"`: 1 on 1 January, else 0.
  - `"is_year_end"`: 1 on 31 December, else 0.
  - `"day_name"`: The name of the day in English: `Monday`.
  - `"month_name"`: The name of the month in English: `January`.
- **dropOriginal** (`boolean`; optional, default `false`): Remove the date column.

Example:
```ts
import { dateParts } from "spinoml/preprocessing/dates";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await dateParts(rawDataset, { columns: ["signup_date"], parts: ["year", "month", "dayofweek"] });
console.log(newDataset.columns);
```

## date_difference (function dateDifference)

Date difference: Elapsed time between two date / datetime columns (selected minus 'other'), or since a fixed reference date, in days, hours, minutes or seconds (fractional). New columns: end_minus_start_days. To rename one: `rename_column`.

Matches `(df[a] - df[b]).dt.total_seconds() / unit`.

Uses absolute instants: values with different UTC offsets are compared correctly.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Date`, `Datetime`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **other** (`string | number | null`; optional, default `null`): The date that is subtracted. The name of a column, or its number from 0. `null` is accepted.
- **reference** (`string | null`; optional, default `null`): A fixed date to subtract, instead of a column: 2024-12-31, or 2024-12-31T18:30:00. Without an offset (+02:00), this time is read in UTC. `null` is accepted.
- **unit** (`"days" | "hours" | "minutes" | "seconds"`; optional, default `"days"`): The unit of the result.
  - `"days"`: Days, with decimals.
  - `"hours"`: Hours, with decimals.
  - `"minutes"`: Minutes, with decimals.
  - `"seconds"`: Seconds, with decimals.

Example:
```ts
import { dateDifference } from "spinoml/preprocessing/dates";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await dateDifference(rawDataset, { columns: ["last_visit"], other: "signup_date", unit: "days" });
console.log(newDataset.columns);
```

## cyclical_encode (function cyclicalEncode)

Cyclical encoding: Map a periodic numeric value (hour, month, day of week, angle…) to two columns sin(2πx/period) and cos(2πx/period), so that the end of the cycle is close to its start. New columns: month_sin and month_cos. To rename one: `rename_column`.

Formula: `x_sin = sin(2πx / P), x_cos = cos(2πx / P)`.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Integer`, `Float`, `Boolean`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **period** (`number`; optional, default `24`): The length of the cycle: 24 for hours, 12 for months, 7 for days of the week. A number ≥ 0.
- **dropOriginal** (`boolean`; optional, default `false`): Remove the original column.

Example:
```ts
import { cyclicalEncode, dateParts } from "spinoml/preprocessing/dates";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const datedDataset = await dateParts(rawDataset, { columns: ["signup_date"], parts: ["month"] });
const newDataset = await cyclicalEncode(datedDataset, { columns: ["signup_date_month"], period: 12 });
console.log(newDataset.columns);
```

## lag (function lag)

Lag / lead: The value of the previous row (or of `periods` rows before; negative: after), in the current order, and within each group with groupBy. The first rows have no previous row: their value is missing. New columns: price_lag1. To rename one: `rename_column`.

Matches `pandas.Series.shift(k)`.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Integer`, `Float`, `Boolean`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **periods** (`number`; optional, default `1`): How many rows before. A negative number: after. A whole number.
- **groupBy** (`string | number | null`; optional, default `null`): Compute inside each group of this column only. The name of a column, or its number from 0. `null` is accepted.

Example:
```ts
import { lag } from "spinoml/preprocessing/dates";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("sales.csv");
const newDataset = await lag(rawDataset, { columns: ["sales"], periods: 7 });
console.log(newDataset.columns);
```

## diff (function diff)

Difference / % change: The difference with the previous row (or with `periods` rows before), or the relative change. The first rows of each group have no previous row: their value is missing. So is a change relative to 0. New columns: price_diff1. To rename one: `rename_column`.

Matches `pandas.Series.diff / pct_change(fill_method=None)`.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Integer`, `Float`, `Boolean`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **periods** (`number`; optional, default `1`): Compare with the row that is this many rows before (negative: after). The first rows of each group have none, so their value is missing. A whole number.
- **mode** (`"diff" | "pct_change"`; optional, default `"diff"`): What is computed.
  - `"diff"`: The difference: this value − the earlier one.
  - `"pct_change"`: The relative change: 0.1 is + 10 %.
- **groupBy** (`string | number | null`; optional, default `null`): Compute inside each group of this column only. The name of a column, or its number from 0. `null` is accepted.

### Differences from the reference

- Change relative to 0: A relative change from 0 is missing (it is not a number). pandas pct_change gives ±inf, or NaN for 0 / 0.

Example:
```ts
import { diff } from "spinoml/preprocessing/dates";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("sales.csv");
const newDataset = await diff(rawDataset, { columns: ["sales"], periods: 1, mode: "pct_change" });
console.log(newDataset.columns);
```

## rolling (function rolling)

Rolling window: A statistic of the last `window` rows, the current one included, within each group with groupBy. The first rows have fewer rows before them than the window: their value is missing, unless minPeriods accepts fewer. closed: "left" leaves the current row out, to predict it without using it. New columns: price_roll3_mean. To rename one: `rename_column`.

Matches `pandas.Series.rolling(window, min_periods, closed="right"|"left")`.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Integer`, `Float`, `Boolean`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **window** (`number`; optional, default `3`): Number of rows in the window, the current one included. A whole number ≥ 1.
- **stat** (`"mean" | "sum" | "min" | "max" | "std" | "median" | "var" | "count" | "quantile"`; optional, default `"mean"`): What is computed on the window.
  - `"mean"`: The mean.
  - `"sum"`: The sum.
  - `"min"`: The smallest value.
  - `"max"`: The largest value.
  - `"std"`: The sample standard deviation (divided by n − 1); missing with fewer than 2 values.
  - `"median"`: The median: half of the values are below it.
  - `"var"`: The sample variance (divided by n − 1); missing with fewer than 2 values.
  - `"count"`: The number of values that are not missing.
  - `"quantile"`: The quantile of level **q**.
- **minPeriods** (`number | null`; optional, default `null`): The fewest values a window needs. null: as many as the window. A whole number ≥ 1.
- **closed** (`"right" | "left"`; optional, default `"right"`): Where the window ends.
  - `"right"`: The window ends with the current row.
  - `"left"`: The window ends with the row before: a value is never used to compute itself.
- **q** (`number`; optional, default `0.5`): The level of the quantile (0.5: the median). A number ≥ 0 and ≤ 1. Only when **stat** is `"quantile"`: refused otherwise.
- **groupBy** (`string | number | null`; optional, default `null`): Compute inside each group of this column only. The name of a column, or its number from 0. `null` is accepted.

Example:
```ts
import { rolling } from "spinoml/preprocessing/dates";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("sales.csv");
const newDataset = await rolling(rawDataset, { columns: ["sales"], window: 7, stat: "mean" });
console.log(newDataset.columns);
```
