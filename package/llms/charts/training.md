# Charts: Training and evaluation

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

The scores of a model, how its training went, and whether more data would help.

## Metrics

Each metric, on the training rows and on the test rows. Its name is `"metric_bars"`.

#### When to use it

To see all the scores at once, and whether the model learned its rows by heart.

#### How to read it

- Close bars: the model works as well on new rows.
- Much better on the training rows: it learned them by heart. Try a simpler model, or more rows.

#### What it needs

- It is drawn from the result of a training (**result**).
- It takes no **columns**.

Signature:
```ts
Chart.create("metric_bars", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
```

### Settings

This chart has no setting.

### Its values

What **data** holds, to draw it with another library or to check a number.

- **columnNames** (`string[]`): The columns drawn.
- **datasetFingerprint** (`string`): The fingerprint of the data.
- **metrics** (`object[]`): Each bar.
  - **name** (`string`): The metric.
  - **value** (`number | null`): Its value.
  - **direction** (`string`): `higher_better`, `lower_better` or `none`.
  - **series** (`string`): The part: `train` or `test`.
- **nSplits** (`number`): The number of splits: each value is the mean over them.
- **modelLabel** (`string`): The model.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";
import { LogisticRegression } from "spinoml/models";

const dataset = await Dataset.load("customers.csv");
const model = new LogisticRegression();
const result = await model.train("churned", dataset, { features: { include: ["age", "visits", "purchases"] } });
const chart = await Chart.create("metric_bars", { result });
await chart.save("metric_bars.svg");
```

## Training loss

The loss of a neural network at each epoch. Its name is `"loss_curve"`.

#### When to use it

To see whether the training of an `MLP` went well, and lasted long enough.

#### How to read it

- It falls, then becomes flat: the training is finished.
- It still falls at the end: give more **epochs**.
- It jumps: lower the **learningRate**.

#### What it needs

- It is drawn from the result of a training (**result**), or a prediction (**output**, **outputsFile** or **predictionRun**).
- It takes no **columns**.
- An `MLP`.

Signature:
```ts
Chart.create("loss_curve", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
```

### Settings

This chart has no setting.

### Its values

What **data** holds, to draw it with another library or to check a number.

- **loss** (`number[]`): The loss of each epoch.
- **stopped** (`number | null`): The epoch where the early stopping stopped.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";
import { MLP } from "spinoml/models";

const dataset = await Dataset.load("customers.csv");
const model = new MLP({ epochs: 60 });
const result = await model.train("churned", dataset, { features: { include: ["age", "visits", "purchases"] } });
const chart = await Chart.create("loss_curve", { result });
await chart.save("loss_curve.svg");
```

## Learning curve

The score with more and more training rows. Its name is `"learning_curve"`.

#### When to use it

To know whether more data would help.

#### How to read it

- The two curves meet: more rows will help little. Try better columns, or another model.
- They stay apart, and the lower one still rises: more rows will help.

#### What it needs

- It is drawn from the result of a training (**result**).
- It takes no **columns**.
- A training result. The model is trained several times, so it can take a while.

Signature:
```ts
Chart.create("learning_curve", ctx: ChartContextInput, request?: ChartRequestInput): Promise<Chart>;
```

### Settings

They go in **options**, the third argument of `Chart.create`.

- **sizes** (`string`; optional, default `"0.1, 0.325, 0.55, 0.775, 1"`): Shares of the training rows, separated by commas: 0.1, 0.5, 1.
- **metric** (`string`; optional, default `""`): The metric drawn, such as roc_auc. An empty text: the main one of the task.

### Its values

What **data** holds, to draw it with another library or to check a number.

- **metric** (`string`): The metric.
- **lines** (`object[]`): Each size tried.
  - **x** (`number`): The training rows.
  - **train, test** (`{ mean: number; std: number; n: number }`): The score on the training rows and on the others: its mean and spread over **n** trainings.
- **xName, title** (`string`): The texts of the chart.
- **logX** (`boolean`): Whether the axis is logarithmic.

### Differences from the reference

- One class: A classification training part with a single class is refused (the point is left out with the reason); scikit-learn fits some models (trees, forests) on it.
- One split: With one split (a hold-out), the spread shown is 0; the sample standard deviation of one score is undefined.

Example:
```ts
import { Chart } from "spinoml/charts";
import { Dataset } from "spinoml/data";
import { RandomForestClassifier } from "spinoml/models";

const dataset = await Dataset.load("customers.csv");
const model = new RandomForestClassifier({ maxDepth: 5 });
const result = await model.train("churned", dataset, { features: { include: ["age", "visits", "purchases"] }, protocol: { kind: "stratified_kfold" } });
const chart = await Chart.create("learning_curve", { result });
await chart.save("learning_curve.svg");
```
