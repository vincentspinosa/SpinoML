# Charts: Counts

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

How many rows there are in each category, and where values are missing.

## Category counts

The number of rows of each category of a column, the most frequent first. Its name is `"categorical_bars"`.

#### When to use it

To see the categories of a column, and the rare ones.

#### How to read it

- The last bar, “Other”, holds the categories that are not drawn (**topN**).
- Many rare categories make many columns once encoded: [rareGroup](llms/preprocessing/otherEncodings.md) puts them together.

#### What it needs

- It is drawn from a dataset (**dataset**).
- One column in **columns**.

Signature:
```ts
Chart.create("categorical_bars", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
```

### Settings

They go in **options**, the third argument of `Chart.create`.

- **topN** (`number`; optional, default `20`): How many categories are drawn, the most frequent first. The others are summed in one bar. A whole number ≥ 1.

### Its values

What **data** holds, to draw it with another library or to check a number.

- **columnNames** (`string[]`): The columns drawn.
- **datasetFingerprint** (`string`): The fingerprint of the data.
- **categories** (`string[]`): The categories drawn.
- **counts** (`number[]`): Their rows.
- **otherCount** (`number`): The rows of the other categories.
- **topN** (`number`): The number of categories asked for.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
const chart = await Chart.create("categorical_bars", { dataset }, { columns: ["city"] });
await chart.save("categorical_bars.svg");
```

## Grouped and stacked bars

The number of rows of each category, split by a second column. Its name is `"grouped_bars"`.

#### When to use it

To compare two columns of categories, for example the customers who left, in each plan.

#### How to read it

- Use `mode: "percent"` to compare shares when the bars have very different sizes.
- The first 60 bars are drawn, and the first 30 colors: “Other” holds the rows of the other colors, and the **warnings** of the chart say it.

#### What it needs

- It is drawn from a dataset (**dataset**).
- One column in **columns**.
- **groupBy**: a column of categories, for one group each.
- The first column goes in **columns**, the second in **groupBy**.

Signature:
```ts
Chart.create("grouped_bars", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
```

### Settings

They go in **options**, the third argument of `Chart.create`.

- **mode** (`"grouped" | "stacked" | "percent"`; optional, default `"grouped"`): How the bars are placed.
  - `"grouped"`: Side by side.
  - `"stacked"`: One above the other.
  - `"percent"`: One above the other, and each bar is 100 %.

### Its values

What **data** holds, to draw it with another library or to check a number.

- **rowName, colName** (`string`): The two columns.
- **rows, cols** (`string[]`): Their categories drawn.
- **counts** (`number[][]`): The number of rows for each pair.
- **otherCounts** (`number[]`): For each bar, the rows whose second category has no color of its own.
- **rowCategories, colCategories** (`number`): How many categories each column has.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
const chart = await Chart.create("grouped_bars", { dataset }, { columns: ["plan"], groupBy: "churned", options: { mode: "percent" } });
await chart.save("grouped_bars.svg");
```

## Missing values

The number of missing cells in each column. Its name is `"missing_bars"`.

#### When to use it

Before the preparation, to decide what to fill and what to remove.

#### How to read it

- A column that is nearly empty rarely helps: [dropColumns](llms/preprocessing/featureSelection.md) removes it.
- For a few gaps, fill them: [imputeSimple](llms/preprocessing/missing.md).

#### What it needs

- It is drawn from a dataset (**dataset**).
- It takes no **columns**.

Signature:
```ts
Chart.create("missing_bars", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
```

### Settings

This chart has no setting.

### Its values

What **data** holds, to draw it with another library or to check a number.

- **columnNames** (`string[]`): The columns drawn.
- **datasetFingerprint** (`string`): The fingerprint of the data.
- **columns** (`string[]`): The columns.
- **missingCounts** (`number[]`): Their missing cells.
- **rowCount** (`number`): The rows of the dataset.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
const chart = await Chart.create("missing_bars", { dataset });
await chart.save("missing_bars.svg");
```
