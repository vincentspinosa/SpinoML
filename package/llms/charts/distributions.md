# Charts: Distributions

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

How the values of one column are spread: where most of them are, and which ones are far from the others.

## Histogram

How many rows fall in each range of values of a column. Its name is `"histogram"`.

#### When to use it

To see the shape of a column of numbers: where most values are, whether there are two groups, and whether some values are far away.

#### How to read it

- Each bar is a range of values, and its height is the number of rows in it.
- A long tail on one side is common for incomes and prices: a [log](llms/preprocessing/transform.md) often helps a linear model.
- Two bumps often mean two kinds of rows mixed together.

#### What it needs

- It is drawn from a dataset (**dataset**).
- One column of numbers in **columns**.

Signature:
```ts
Chart.create("histogram", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
```

### Settings

They go in **options**, the third argument of `Chart.create`.

- **binCount** (`number | null`; optional, default `null`): The number of bars. null: chosen from the data (Freedman–Diaconis rule). A whole number ≥ 1.

### Its values

What **data** holds, to draw it with another library or to check a number.

- **columnNames** (`string[]`): The columns drawn.
- **datasetFingerprint** (`string`): The fingerprint of the data.
- **binEdges** (`number[]`): The limits of the bars.
- **counts** (`number[]`): The number of rows in each bar.
- **binCount** (`number`): The number of bars.
- **rule** (`string`): How the number of bars was chosen.

### Differences from the reference

- Bin count: The Freedman–Diaconis bin count (numpy's "fd" rule) is kept between 1 and 100 bins; numpy does not cap it.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
const chart = await Chart.create("histogram", { dataset }, { columns: ["income"] });
await chart.save("histogram.svg");
```

## Box plots

The median, the quartiles and the far values of a column, for each group. Its name is `"box_grouped"`.

#### When to use it

To compare a column of numbers between groups, for example the spending of each plan.

#### How to read it

- The box holds the middle half of the rows, and the line inside is the median.
- The whiskers reach the last values within 1.5 times the height of the box.
- The points are the values beyond them: possible outliers, to look at before removing anything.
- With more than 50 groups, the first 50 are drawn: the title and the **warnings** of the chart say it.

#### What it needs

- It is drawn from a dataset (**dataset**).
- One column of numbers in **columns**.
- **groupBy**: a column of categories, for one group each.

Signature:
```ts
Chart.create("box_grouped", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
```

### Settings

This chart has no setting.

### Its values

What **data** holds, to draw it with another library or to check a number.

- **column** (`string`): The column drawn.
- **by** (`string | null`): The column of the groups.
- **groups** (`string[]`): The groups drawn.
- **groupCount** (`number`): How many groups the column has: the first 50 are drawn.
- **boxes** (`object[]`): The box of each group.
  - **q1, q2, q3** (`number`): The quartiles; **q2** is the median.
  - **low, high** (`number`): The ends of the whiskers.
  - **outliers** (`number[]`): The values beyond the whiskers.
  - **n** (`number`): The number of rows.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
const chart = await Chart.create("box_grouped", { dataset }, { columns: ["spending"], groupBy: "plan" });
await chart.save("box_grouped.svg");
```
