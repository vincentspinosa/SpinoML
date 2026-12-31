# Charts: Relations and trends

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

How columns go together, and how a value changes over the rows or over time.

## Scatter plot

One point for each row, placed by two columns; a color, a size and a trend line can be added. Its name is `"scatter_trend"`.

#### When to use it

To see how two columns of numbers go together, up to a few thousand rows. With more, the points cover each other: use Hexagonal bins (in this file).

#### How to read it

- A cloud that rises or falls shows a relation; a round cloud shows none.
- A curve means that a straight line, or a linear regression, will miss something.
- With **colorBy**, see whether the groups are apart.

#### What it needs

- It is drawn from a dataset (**dataset**).
- 2 columns of numbers in **columns**.

Signature:
```ts
Chart.create("scatter_trend", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
```

### Settings

They go in **options**, the third argument of `Chart.create`.

- **colorBy** (`string`; optional, default `""`): The column that gives the points their colour.
- **sizeBy** (`string`; optional, default `""`): The numeric column that gives the points their size.
- **trend** (`"none" | "ols" | "lowess"`; optional, default `"none"`): A line through the points.
  - `"none"`: No line.
  - `"ols"`: A straight line (least squares).
  - `"lowess"`: A curve that follows the points.
- **lowessFrac** (`number`; optional, default `0.6666666666666666`): The share of the points that each place of the lowess curve looks at: a larger one is smoother. A number > 0 and ≤ 1.
- **seed** (`string`; optional, default `"0"`): The same seed draws the same rows again. Digits only: a text such as `"42"`, a whole number or a bigint.

### Its values

What **data** holds, to draw it with another library or to check a number.

- **xName, yName** (`string`): The two columns.
- **x, y** (`number[]`): The place of each point.
- **rowIndices** (`number[]`): Its row in the data, from 0.
- **color** (`object | null`): The column of the colors.
  - **name** (`string`): The column.
  - **labels** (`string[] | undefined`): Its categories.
  - **codes** (`number[] | undefined`): The category of each point, as its position in **labels**.
  - **values** (`number[] | undefined`): For a column of numbers: its values.
- **size** (`object | null`): The column of the sizes.
  - **name** (`string`): The column.
  - **values** (`number[]`): Its value for each point.
- **trend** (`object | null`): The line drawn.
  - **kind** (`string`): `ols` or `lowess`.
  - **x, y** (`number[]`): Its points.
  - **slope, intercept** (`number | undefined`): A straight line: its slope, and its value at 0.
- **sampled** (`boolean`): true: more than 5,000 rows, so a part of them is drawn, chosen with **seed**.

### Differences from the reference

- LOWESS with tied x: When x values are tied at the edge of a point's neighbourhood, statsmodels and SpinoML can include different tied points, which changes the curve slightly there.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
const chart = await Chart.create("scatter_trend", { dataset }, { columns: ["visits", "purchases"], options: { colorBy: "plan", trend: "ols" } });
await chart.save("scatter_trend.svg");
```

## Hexagonal bins

The number of rows in each small area, for two columns. Its name is `"hexbin"`.

#### When to use it

Instead of a scatter plot, when there are thousands of rows.

#### How to read it

- The darker a hexagon, the more rows it holds.
- Several dark areas often mean several kinds of rows.

#### What it needs

- It is drawn from a dataset (**dataset**).
- 2 columns of numbers in **columns**.

Signature:
```ts
Chart.create("hexbin", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
```

### Settings

They go in **options**, the third argument of `Chart.create`.

- **gridSize** (`number`; optional, default `20`): How many hexagons across the chart: more of them show finer details. A whole number ≥ 2 and ≤ 100.

### Its values

What **data** holds, to draw it with another library or to check a number.

- **columnNames** (`string[]`): The columns drawn.
- **datasetFingerprint** (`string`): The fingerprint of the data.
- **centersX, centersY** (`number[]`): The centre of each hexagon, 0 to 1 on each axis.
- **counts** (`number[]`): Its number of rows.
- **hexRadius** (`number`): The size of a hexagon.
- **nFinite** (`number`): The rows drawn: those that have both values.
- **gridSize** (`number`): The number of hexagons across.
- **xRange, yRange** (`[number, number]`): The smallest and largest value of each column.

### Differences from the reference

- Lattice: Pointy-top hexagons on the axes scaled to [0, 1], gridSize hexagons across (each point counted in its nearest hexagon); matplotlib's hexbin uses another lattice, so the cells differ while each count is exact for its own lattice.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
const chart = await Chart.create("hexbin", { dataset }, { columns: ["visits", "purchases"] });
await chart.save("hexbin.svg");
```

## Correlation matrix

The correlation of every pair of numeric columns. Its name is `"correlation_heatmap"`.

#### When to use it

To see at once which columns go together, before training a model.

#### How to read it

- 1: the two columns rise together. −1: one falls when the other rises. Near 0: no simple relation.
- Two columns near 1 or −1 say nearly the same thing: [correlationFilter](llms/preprocessing/featureSelection.md) removes one of them.
- A correlation does not say that one causes the other, and a curve can have a correlation of 0.

#### What it needs

- It is drawn from a dataset (**dataset**).
- Any number of columns of numbers in **columns**. Without it: every numeric column.

Signature:
```ts
Chart.create("correlation_heatmap", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
```

### Settings

They go in **options**, the third argument of `Chart.create`.

- **method** (`"pearson" | "spearman" | "kendall"`; optional, default `"pearson"`): Which correlation is drawn.
  - `"pearson"`: How close the points are to a straight line.
  - `"spearman"`: How well one column goes up (or down) with the other, on the ranks: a curve counts too.
  - `"kendall"`: The same idea, by counting the pairs of rows in the same order. For small datasets and many equal values.

### Its values

What **data** holds, to draw it with another library or to check a number.

- **columnNames** (`string[]`): The columns drawn.
- **datasetFingerprint** (`string`): The fingerprint of the data.
- **method** (`string`): The coefficient.
- **matrix** (`Array<Array<number | null>>`): The correlation of each pair.
- **pairwiseCounts** (`number[][]`): The rows used for each pair.
- **undefinedReasons** (`Array<Array<string | null>>`): Why one can't be computed.

### Differences from the reference

- Columns: The matrix covers the selected numeric columns in dataset order; a column without any number is left out. Pearson r uses corrected two-pass sums, so nearly constant columns keep full precision (pandas loses them to cancellation).

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("customers.csv");
const chart = await Chart.create("correlation_heatmap", { dataset }, { columns: ["age", "income", "visits", "purchases", "spending"] });
await chart.save("correlation_heatmap.svg");
```

## Line

The values of one column or more, in the order of the rows or along another column. Its name is `"line"`.

#### When to use it

For data in time: sales by day, a temperature by hour.

#### How to read it

- Look for a trend, for cycles, and for sudden changes.
- A gap in the line is a missing value.

#### What it needs

- It is drawn from a dataset (**dataset**).
- 1 to 6 columns of numbers in **columns**.

Signature:
```ts
Chart.create("line", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
```

### Settings

They go in **options**, the third argument of `Chart.create`.

- **xColumn** (`string`; optional, default `""`): The column of the horizontal axis: numbers or dates. An empty text: the order of the rows.

### Its values

What **data** holds, to draw it with another library or to check a number.

- **xName** (`string`): The horizontal axis: a column, or `row`.
- **x** (`number[]`): Its values; for dates, the milliseconds since 1970 (UTC).
- **dates** (`true | undefined`): Whether **x** holds dates.
- **series** (`Array<{ name: string; y: Array<number | null> }>`): The values of each column.
- **rowIndices** (`number[]`): The row of each point, from 0.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";

const dataset = await Dataset.load("sales.csv");
const chart = await Chart.create("line", { dataset }, { columns: ["sales", "orders"], options: { xColumn: "day" } });
await chart.save("line.svg");
```
