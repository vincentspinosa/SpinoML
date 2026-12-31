# Charts: Clusters and anomalies

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

What the models without a target found: groups of similar rows, and unusual rows.

## Clusters

The rows on two columns, colored by cluster. Its name is `"cluster_scatter"`.

#### When to use it

To see what the groups of a `KMeans` are.

#### How to read it

- Groups that are well apart are easy to describe.
- Groups that overlap here can be apart on the other columns: try several pairs.

#### What it needs

- It is drawn from the result of a training (**result**), or a prediction (**output**, **outputsFile** or **predictionRun**).
- 2 columns of numbers in **columns**.
- A `KMeans`, and two columns of the data in **columns**.

Signature:
```ts
Chart.create("cluster_scatter", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
```

### Settings

They go in **options**, the third argument of `Chart.create`.

- **evalSet** (`string`; optional, default `"auto"`): Which rows are drawn.
  - `"auto"`: The rows that the model has not seen: every row for a cross-validation, else the validation part, else the test part. With no such rows, the training rows.
  - `"test"`: The test part.
  - `"validation"`: The validation part.
  - `"train"`: The training rows: the model has seen them, so the result is too good.
  - `"oof"`: The predictions of a cross-validation: each row predicted by a model that did not see it.

### Its values

What **data** holds, to draw it with another library or to check a number.

- **xName, yName** (`string`): The two columns.
- **clusters** (`string[]`): The clusters.
- **points** (`Array<[number, number, number]>`): Each row: its two values, and its cluster.
- **rowIds** (`string[]`): The identifiers of the rows.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";
import { KMeans } from "spinoml/models";

const dataset = await Dataset.load("customers.csv");
const model = new KMeans({ nClusters: 3 });
const result = await model.train(null, dataset, { features: { include: ["visits", "purchases"] } });
const chart = await Chart.create("cluster_scatter", { result }, { columns: ["visits", "purchases"] });
await chart.save("cluster_scatter.svg");
```

## Silhouette

How well each row fits in its cluster. Its name is `"silhouette"`.

#### When to use it

To judge a clustering, and to compare several numbers of clusters.

#### How to read it

- Near 1, the row is well inside its cluster. Near 0, it is between two. Below 0, it is closer to another one.
- The dashed line is the mean: the higher, the better.
- Good: clusters of similar widths that all pass the dashed line.

#### What it needs

- It is drawn from the result of a training (**result**).
- It takes no **columns**.
- The training result of a `KMeans`.

Signature:
```ts
Chart.create("silhouette", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
```

### Settings

This chart has no setting.

### Its values

What **data** holds, to draw it with another library or to check a number.

- **clusters** (`Array<{ name: string; values: number[] }>`): The silhouettes of each cluster, in order.
- **mean** (`number`): Their mean.
- **n** (`number`): The number of rows.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";
import { KMeans } from "spinoml/models";

const dataset = await Dataset.load("customers.csv");
const model = new KMeans({ nClusters: 3 });
const result = await model.train(null, dataset, { features: { include: ["visits", "purchases"] } });
const chart = await Chart.create("silhouette", { result });
await chart.save("silhouette.svg");
```

## Elbow

The quality of a clustering for each number of clusters. Its name is `"elbow"`.

#### When to use it

To choose **nClusters** of a `KMeans`.

#### How to read it

- The inertia always goes down. Look for the bend: after it, another cluster brings little.
- The silhouette, on the second axis, is best at its highest point.

#### What it needs

- It is drawn from the result of a training (**result**).
- It takes no **columns**.
- The training result of a `KMeans`. The model is trained once for each number, so it can take a while.

Signature:
```ts
Chart.create("elbow", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
```

### Settings

They go in **options**, the third argument of `Chart.create`.

- **kMax** (`number`; optional, default `10`): The largest number of clusters tried. A whole number ≥ 2 and ≤ 40.

### Its values

What **data** holds, to draw it with another library or to check a number.

- **algorithm** (`string`): The model.
- **ks** (`number[]`): The numbers of clusters tried.
- **series** (`Array<{ name: string; values: number[]; axis: number }>`): The inertia and the mean silhouette.
- **current** (`number`): The number of clusters of your model.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";
import { KMeans } from "spinoml/models";

const dataset = await Dataset.load("customers.csv");
const model = new KMeans({ nClusters: 3 });
const result = await model.train(null, dataset, { features: { include: ["visits", "purchases"] } });
const chart = await Chart.create("elbow", { result });
await chart.save("elbow.svg");
```

## Anomaly scores

How many rows have each anomaly score, and the limit above which a row is unusual. Its name is `"anomaly_scores"`.

#### When to use it

To choose **contamination** of an `IsolationForest`.

#### How to read it

- The further to the right, the more unusual the row.
- The rows beyond the vertical line are the anomalies.
- A small group far to the right is a clear sign; a long smooth tail means that the limit is a choice.

#### What it needs

- It is drawn from the result of a training (**result**), or a prediction (**output**, **outputsFile** or **predictionRun**).
- It takes no **columns**.
- An `IsolationForest`.

Signature:
```ts
Chart.create("anomaly_scores", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
```

### Settings

They go in **options**, the third argument of `Chart.create`.

- **evalSet** (`string`; optional, default `"auto"`): Which rows are drawn.
  - `"auto"`: The rows that the model has not seen: every row for a cross-validation, else the validation part, else the test part. With no such rows, the training rows.
  - `"test"`: The test part.
  - `"validation"`: The validation part.
  - `"train"`: The training rows: the model has seen them, so the result is too good.
  - `"oof"`: The predictions of a cross-validation: each row predicted by a model that did not see it.
- **bins** (`number`; optional, default `40`): The number of bars. A whole number ≥ 2 and ≤ 200.

### Its values

What **data** holds, to draw it with another library or to check a number.

- **title, xName** (`string`): The texts of the chart.
- **edges** (`number[]`): The limits of the bars.
- **counts** (`number[][]`): The rows in each bar.
- **names** (`string[]`): The name of each series.
- **marks** (`Array<{ x: number; label: string }>`): The limit of the model.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";
import { IsolationForest } from "spinoml/models";

const dataset = await Dataset.load("customers.csv");
const model = new IsolationForest({ contamination: 0.05 });
const result = await model.train(null, dataset, { features: { include: ["age", "visits", "purchases", "spending"] } });
const chart = await Chart.create("anomaly_scores", { result });
await chart.save("anomaly_scores.svg");
```
